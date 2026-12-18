import pathlib

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = pathlib.Path("reports/figures/basic")
OUT.mkdir(parents=True, exist_ok=True)
TICKS = np.log([1e6, 1e7, 1e8, 1e9])
LABELS = ["$1M", "$10M", "$100M", "$1B"]

# 1. Data, split by time (same split as every other model)
films = pd.read_csv("data/processed/features.csv")
films = films[films["has_budget"] == 1]
features = list(pd.read_csv("data/processed/feature_groups.csv")["feature"])

train = films[films["release_year"] <= 2019]             # learn from 2000-2019
test = films[films["release_year"] >= 2022]              # predict 2022-2025
fit_part = train[train["release_year"] <= 2015]          # for choosing alpha: learn from 2000-2015 ...
valid = train[train["release_year"] >= 2016]             # ... and check on 2016-2019
y_train, y_test = train["log_gross_adj"], test["log_gross_adj"]
print(f"{len(train)} training films, {len(test)} test films, {len(features)} features")


def score(y_true, y_pred):
    miss = np.abs(y_pred - y_true)
    return {"R2": round(r2_score(y_true, y_pred), 3),
            "typical miss (x)": round(float(np.exp(np.median(miss))), 2),
            "within 2x": round(float(np.mean(miss <= np.log(2))), 3)}


def lasso(alpha):
    # fill gaps with the median, rescale features to the same scale, then fit lasso.
    # Lasso is ridge's cousin: its penalty can push a coefficient exactly to zero, so it also selects features.
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         Lasso(alpha=alpha, max_iter=100000, random_state=0))


def rmse(model, data):
    return float(np.sqrt(np.mean((model.predict(data[features]) - data["log_gross_adj"]) ** 2)))


# 2. Choosing alpha (alpha is on the scale of standardized features, so it is much smaller than ridge's)
alphas = [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3]
rows = []
for alpha in alphas:
    m = lasso(alpha).fit(fit_part[features], fit_part["log_gross_adj"])
    rows.append({"alpha": alpha, "error on 2000-2015": rmse(m, fit_part), "error on 2016-2019": rmse(m, valid),
                 "features kept": int(np.sum(m[-1].coef_ != 0))})
curve = pd.DataFrame(rows)
print("\nError (RMSE of ln gross) and number of features kept for each alpha:")
print(curve.round(4).to_string(index=False))

# Same rule as ridge: the STRONGEST penalty whose validation error is within 0.2% of the best
# (a simpler model with the same accuracy). For lasso this also means the fewest features.
best = curve.loc[curve["error on 2016-2019"] <= curve["error on 2016-2019"].min() * 1.002, "alpha"].max()
print(f"chosen alpha = {best}")

# 3. Final model on all of 2000-2019, compared with plain linear regression
final = lasso(best).fit(train[features], y_train)
plain = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LinearRegression()).fit(train[features], y_train)
lasso_pred = final.predict(test[features])

results = pd.DataFrame({"always guess the average": score(y_test, np.full(len(test), y_train.mean())),
                        "plain linear regression": score(y_test, plain.predict(test[features])),
                        f"lasso (alpha = {best})": score(y_test, lasso_pred)}).T
print("\nScores on the 2022-2025 films:")
print(results.to_string())

# 4. Which features did lasso keep?
coefs = pd.Series(final[-1].coef_, index=features)
kept = coefs[coefs != 0].sort_values(key=abs, ascending=False)
print(f"\nLasso kept {len(kept)} of {len(features)} features (coefficients per standard deviation of the feature):")
print(kept.round(3).to_string())
dropped = [f for f in features if coefs[f] == 0]
print(f"\nDropped ({len(dropped)}): {', '.join(dropped)}")

groups = pd.read_csv("data/processed/feature_groups.csv").set_index("feature")["group"]
by_group = pd.DataFrame({"features": groups.value_counts(), "kept": groups[kept.index].value_counts()}).fillna(0).astype(int)
print("\nFeatures kept, by group:")
print(by_group.to_string())

# A sparser lasso shows which features survive the strongest penalties (the order they stay in is a ranking)
print("\nFeatures that survive stronger penalties (fit on 2000-2019; test R2 shows the price of sparsity):")
for strong in (0.03, 0.1, 0.3):
    m = lasso(strong).fit(train[features], y_train)
    c = pd.Series(m[-1].coef_, index=features)
    c = c[c != 0].sort_values(key=abs, ascending=False)
    print(f"  alpha = {strong}: {len(c)} features, test R2 = {r2_score(y_test, m.predict(test[features])):.3f}: "
          + ", ".join(f"{k} ({v:+.2f})" for k, v in c.items()))

# 5. Pictures
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(curve["alpha"], curve["error on 2000-2015"], marker="o", color="#3b6ea5", label="films it learned from (2000-2015)")
ax.plot(curve["alpha"], curve["error on 2016-2019"], marker="o", color="#b23a48", label="films it did not see (2016-2019)")
ax.axvline(best, color="k", ls="--", lw=1)
ax.set(xscale="log", xlabel="Penalty strength (alpha)", ylabel="Error (RMSE of ln gross)",
       title="Lasso: error by penalty strength")
ax.legend(frameon=False, loc="upper left")
ax2 = ax.twinx()
ax2.plot(curve["alpha"], curve["features kept"], color="gray", ls=":", marker="s", ms=3)
ax2.set_ylabel("Features kept (dotted)")
fig.tight_layout()
fig.savefig(OUT / "lasso_alpha_curve.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 5.5))
ax.scatter(np.exp(lasso_pred), np.exp(y_test), s=10, alpha=0.5, color="#3b6ea5")
lim = [1e5, 1.2e9]
ax.plot(lim, lim, "k--", lw=1)
ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="Predicted gross (2025 dollars)",
       ylabel="Actual gross (2025 dollars)", title="Lasso regression: 2022-2025 films")
ax.set_xticks(np.exp(TICKS)); ax.set_xticklabels(LABELS); ax.set_yticks(np.exp(TICKS)); ax.set_yticklabels(LABELS)
fig.tight_layout()
fig.savefig(OUT / "lasso_pred_vs_actual.png", dpi=150)
plt.close(fig)
print(f"\nsaved figures in {OUT}/")
