"""
XGBOOST: trees built one after another, each fixing the mistakes of the ones before it.

The idea
    A random forest grows its trees independently and averages them. XGBoost ("gradient boosting")
    grows them in sequence: the first tree makes a rough prediction, the second tree is trained to
    correct that tree's errors, the third corrects what is still wrong, and so on. Each tree adds a
    small correction (set by the learning rate). Too few rounds underfit; too many overfit.

Steps
    1. Load the films and split by time: learn from 2000-2019, test on 2022-2025.
    2. Choosing settings: fit on 2000-2015 and watch the error on 2016-2019 after every round.
       Pick the tree depth and number of rounds where that error is lowest.
    3. Refit on all of 2000-2019 with that many rounds and score on 2022-2025.
    4. Look inside: which features matter? (shuffle one feature and see how much the score drops.)
    5. Pictures, including the training-vs-validation loss curve.

XGBoost handles missing values by itself, so nothing is filled in.

Usage (from repo root):   python src/models/xgboost_model.py        (needs: python -m pip install xgboost)
"""
import pathlib

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score

try:
    from xgboost import XGBRegressor
except ImportError:
    raise SystemExit("xgboost is not installed. Run:  python -m pip install xgboost")

OUT = pathlib.Path("reports/figures/basic")
OUT.mkdir(parents=True, exist_ok=True)
TICKS = np.log([1e6, 1e7, 1e8, 1e9])
LABELS = ["$1M", "$10M", "$100M", "$1B"]
LEARNING_RATE, MAX_ROUNDS = 0.05, 600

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


def booster(depth, rounds):
    # subsample / colsample: each tree sees 80% of the films and features, which reduces overfitting
    return XGBRegressor(n_estimators=rounds, learning_rate=LEARNING_RATE, max_depth=depth,
                        subsample=0.8, colsample_bytree=0.8, random_state=0, eval_metric="rmse")


# ---------------------------------------------------------------------------
# 2. Choosing the depth and the number of rounds
# ---------------------------------------------------------------------------
results_by_depth = {}
for depth in (2, 3, 4, 6):
    m = booster(depth, MAX_ROUNDS)
    m.fit(fit_part[features], fit_part["log_gross_adj"],
          eval_set=[(fit_part[features], fit_part["log_gross_adj"]), (valid[features], valid["log_gross_adj"])],
          verbose=False)
    history = m.evals_result()
    learned = np.array(history["validation_0"]["rmse"])      # error on the films it is learning from
    unseen = np.array(history["validation_1"]["rmse"])       # error on 2016-2019, which it never trains on
    results_by_depth[depth] = (learned, unseen)

summary = pd.DataFrame({"tree depth": list(results_by_depth),
                        "best round": [int(u.argmin()) + 1 for _, u in results_by_depth.values()],
                        "error on 2016-2019 at best round": [float(u.min()) for _, u in results_by_depth.values()]})
print("\nBest validation error for each tree depth:")
print(summary.round(3).to_string(index=False))
best_depth = int(summary.loc[summary["error on 2016-2019 at best round"].idxmin(), "tree depth"])
best_round = int(summary.loc[summary["tree depth"] == best_depth, "best round"].iloc[0])
rounds = int(round(best_round * 1.1))                    # a bit more data at the final fit, so a few more rounds
print(f"chosen: depth {best_depth}, {rounds} rounds")

# ---------------------------------------------------------------------------
# 3. Final model
# ---------------------------------------------------------------------------
final = booster(best_depth, rounds).fit(train[features], y_train)
pred = final.predict(test[features])
results = pd.DataFrame({"always guess the average": score(y_test, np.full(len(test), y_train.mean())),
                        "xgboost": score(y_test, pred)}).T
print("\nScores on the 2022-2025 films:")
print(results.to_string())

# ---------------------------------------------------------------------------
# 4. Look inside: shuffle one feature at a time; a big drop in R2 means the model relied on it
# ---------------------------------------------------------------------------
shuffled = permutation_importance(final, test[features], y_test, n_repeats=5, random_state=0, scoring="r2")
importance = pd.Series(shuffled.importances_mean, index=features).sort_values(ascending=False)
print("\nMost important features (drop in test R2 when the feature is shuffled):")
print(importance.head(10).round(3).to_string())

# ---------------------------------------------------------------------------
# 5. Pictures
# ---------------------------------------------------------------------------
learned, unseen = results_by_depth[best_depth]
fig, ax = plt.subplots(figsize=(7.5, 4.5))
ax.plot(range(1, MAX_ROUNDS + 1), learned, color="#3b6ea5", label="films it learns from (2000-2015)")
ax.plot(range(1, MAX_ROUNDS + 1), unseen, color="#b23a48", label="films it does not see (2016-2019)")
ax.axvline(best_round, color="k", ls="--", lw=1)
ax.set(xlabel="Boosting round (number of trees)", ylabel="Error (RMSE of ln gross)",
       title="XGBoost: error falls on the training films, then stops improving on new ones")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(OUT / "xgboost_loss_curve.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 5.5))
ax.scatter(np.exp(pred), np.exp(y_test), s=10, alpha=0.5, color="#3b6ea5")
lim = [1e5, 1.2e9]
ax.plot(lim, lim, "k--", lw=1)
ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="Predicted gross (2025 dollars)",
       ylabel="Actual gross (2025 dollars)", title="XGBoost: 2022-2025 films")
ax.set_xticks(np.exp(TICKS)); ax.set_xticklabels(LABELS); ax.set_yticks(np.exp(TICKS)); ax.set_yticklabels(LABELS)
fig.tight_layout()
fig.savefig(OUT / "xgboost_pred_vs_actual.png", dpi=150)
plt.close(fig)
print(f"\nsaved figures in {OUT}/")
