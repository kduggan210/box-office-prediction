"""
RANDOM FOREST: many decision trees, averaged.

The idea
    A decision tree predicts by asking a chain of yes/no questions ("is the budget over $50M? is it a
    sequel?") and ending at an average gross. One tree is jumpy and overfits, so a random forest grows
    many trees, each on a random sample of films and a random subset of features, and averages them.
    Unlike linear regression, trees can capture "it depends" patterns without being told.

Steps
    1. Load the films and split by time: learn from 2000-2019, test on 2022-2025.
    2. Choosing tree depth: fit on 2000-2015 and measure the error on 2016-2019. Deeper trees fit the
       training films better but can overfit.
    3. Check how many trees are enough (the error flattens out).
    4. Refit on all of 2000-2019 and score on 2022-2025.
    5. Look inside: which features matter? (shuffle one feature and see how much the score drops.)
    6. Pictures.

Usage (from repo root):   python src/models/random_forest.py        (about a minute or two)
"""
import pathlib

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline

OUT = pathlib.Path("reports/figures/basic")
OUT.mkdir(parents=True, exist_ok=True)
TICKS = np.log([1e6, 1e7, 1e8, 1e9])
LABELS = ["$1M", "$10M", "$100M", "$1B"]

# ---------------------------------------------------------------------------
# 1. Data, split by time
# ---------------------------------------------------------------------------
films = pd.read_csv("data/processed/features.csv")
films = films[films["has_budget"] == 1]
features = list(pd.read_csv("data/processed/feature_groups.csv")["feature"])

train = films[films["release_year"] <= 2019]
test = films[films["release_year"] >= 2022]
fit_part = train[train["release_year"] <= 2015]          # for choosing settings: learn from 2000-2015 ...
valid = train[train["release_year"] >= 2016]             # ... and check on 2016-2019
y_train, y_test = train["log_gross_adj"], test["log_gross_adj"]
print(f"{len(train)} training films, {len(test)} test films, {len(features)} features")


def score(y_true, y_pred):
    miss = np.abs(y_pred - y_true)
    return {"R2": round(r2_score(y_true, y_pred), 3),
            "typical miss (x)": round(float(np.exp(np.median(miss))), 2),
            "within 2x": round(float(np.mean(miss <= np.log(2))), 3)}


def forest(trees, depth):
    # gaps are filled with the median; min_samples_leaf=3 stops trees from memorizing single films
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestRegressor(n_estimators=trees, max_depth=depth, min_samples_leaf=3,
                                               n_jobs=-1, random_state=0))


def rmse(model, data):
    return float(np.sqrt(np.mean((model.predict(data[features]) - data["log_gross_adj"]) ** 2)))


# ---------------------------------------------------------------------------
# 2. Choosing the tree depth
# ---------------------------------------------------------------------------
depths = [2, 4, 6, 8, 12, None]                          # None = grow trees as deep as the data allows
rows = []
for depth in depths:
    m = forest(200, depth).fit(fit_part[features], fit_part["log_gross_adj"])
    rows.append({"max depth": "unlimited" if depth is None else depth,
                 "error on 2000-2015": rmse(m, fit_part), "error on 2016-2019": rmse(m, valid)})
curve = pd.DataFrame(rows)
print("\nError (RMSE of ln gross) for each tree depth:")
print(curve.round(3).to_string(index=False))
best_depth = depths[int(curve["error on 2016-2019"].idxmin())]
print(f"chosen depth = {best_depth if best_depth is not None else 'unlimited'}")

# ---------------------------------------------------------------------------
# 3. How many trees are enough? (error on 2016-2019 as trees are added one by one)
# ---------------------------------------------------------------------------
imputer = SimpleImputer(strategy="median").fit(fit_part[features])
big = RandomForestRegressor(n_estimators=300, max_depth=best_depth, min_samples_leaf=3, n_jobs=-1, random_state=0)
big.fit(imputer.transform(fit_part[features]), fit_part["log_gross_adj"])
per_tree = np.array([t.predict(imputer.transform(valid[features])) for t in big.estimators_])
running_average = np.cumsum(per_tree, axis=0) / np.arange(1, len(per_tree) + 1)[:, None]
tree_error = np.sqrt(((running_average - valid["log_gross_adj"].values) ** 2).mean(axis=1))

# ---------------------------------------------------------------------------
# 4. Final model
# ---------------------------------------------------------------------------
final = forest(300, best_depth).fit(train[features], y_train)
pred = final.predict(test[features])
results = pd.DataFrame({"always guess the average": score(y_test, np.full(len(test), y_train.mean())),
                        "random forest": score(y_test, pred)}).T
print("\nScores on the 2022-2025 films:")
print(results.to_string())

# ---------------------------------------------------------------------------
# 5. Look inside: shuffle one feature at a time; a big drop in R2 means the model relied on it
# ---------------------------------------------------------------------------
shuffled = permutation_importance(final, test[features], y_test, n_repeats=5, random_state=0, scoring="r2")
importance = pd.Series(shuffled.importances_mean, index=features).sort_values(ascending=False)
print("\nMost important features (drop in test R2 when the feature is shuffled):")
print(importance.head(10).round(3).to_string())

# ---------------------------------------------------------------------------
# 6. Pictures
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
x = range(len(curve))
ax[0].plot(x, curve["error on 2000-2015"], marker="o", color="#3b6ea5", label="films it learned from (2000-2015)")
ax[0].plot(x, curve["error on 2016-2019"], marker="o", color="#b23a48", label="films it did not see (2016-2019)")
ax[0].set_xticks(list(x)); ax[0].set_xticklabels(curve["max depth"].astype(str))
ax[0].set(xlabel="Maximum tree depth", ylabel="Error (RMSE of ln gross)", title="Deeper trees fit the past better")
ax[0].legend(frameon=False, fontsize=8)
ax[1].plot(range(1, len(tree_error) + 1), tree_error, color="#b23a48")
ax[1].set(xlabel="Number of trees", ylabel="Error on 2016-2019", title="More trees help, then flatten")
fig.tight_layout()
fig.savefig(OUT / "random_forest_tuning.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 5.5))
ax.scatter(np.exp(pred), np.exp(y_test), s=10, alpha=0.5, color="#3b6ea5")
lim = [1e5, 1.2e9]
ax.plot(lim, lim, "k--", lw=1)
ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="Predicted gross (2025 dollars)",
       ylabel="Actual gross (2025 dollars)", title="Random forest: 2022-2025 films")
ax.set_xticks(np.exp(TICKS)); ax.set_xticklabels(LABELS); ax.set_yticks(np.exp(TICKS)); ax.set_yticklabels(LABELS)
fig.tight_layout()
fig.savefig(OUT / "random_forest_pred_vs_actual.png", dpi=150)
plt.close(fig)
print(f"\nsaved figures in {OUT}/")
