import pathlib

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBRegressor
except ImportError:
    raise SystemExit("xgboost is not installed. Run:  python -m pip install xgboost")

OUT = pathlib.Path("reports/tables")
OUT.mkdir(parents=True, exist_ok=True)
RIDGE_ALPHA, FOREST_DEPTH, FOREST_TREES = 10, 12, 300
XGBOOST_DEPTH, XGBOOST_ROUNDS = 6, 167
N_BOOT, N_SEEDS = 5000, 10
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

# ---------------------------------------------------------------- data
everything = pd.read_csv("data/processed/features.csv")
groups = pd.read_csv("data/processed/feature_groups.csv")
features = list(groups["feature"])
by_group = {g: list(d["feature"]) for g, d in groups.groupby("group", sort=False)}
budget_cols = by_group["budget"]
films = everything[everything["has_budget"] == 1]
train = films[films["release_year"] <= 2019]
test = films[films["release_year"] >= 2022]
y_train, y_test = train["log_gross_adj"].values, test["log_gross_adj"].values
print(f"{len(everything)} wide releases, {len(films)} with a budget; "
      f"{len(train)} training and {len(test)} test films, {len(features)} features")


# ---------------------------------------------------------------- models and metrics
def make(name, seed=0):
    if name == "linear":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LinearRegression())
    if name == "ridge":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
    if name == "forest":
        return make_pipeline(SimpleImputer(strategy="median"),
                             RandomForestRegressor(n_estimators=FOREST_TREES, max_depth=FOREST_DEPTH,
                                                   min_samples_leaf=3, n_jobs=-1, random_state=seed))
    if name == "xgboost":
        return XGBRegressor(n_estimators=XGBOOST_ROUNDS, learning_rate=0.05, max_depth=XGBOOST_DEPTH,
                            subsample=0.8, colsample_bytree=0.8, random_state=seed)
    raise ValueError(name)


MODELS = ["linear", "ridge", "forest", "xgboost"]


def fit_predict(name, cols, fit_data, predict_data, seed=0):
    m = make(name, seed).fit(fit_data[cols], fit_data["log_gross_adj"])
    return m.predict(predict_data[cols])


def metrics(y, p):
    miss = np.abs(p - y)
    return {"R2": r2_score(y, p), "typical miss": float(np.exp(np.median(miss))),
            "within 2x": float(np.mean(miss <= np.log(2)))}


def boot_metrics(y, preds, idx):
    """Metrics for every bootstrap resample at once. preds: dict name -> array. Returns name -> metric -> (B,)."""
    Y = y[idx]
    sst = ((Y - Y.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
    out = {}
    for name, p in preds.items():
        P = p[idx]
        miss = np.abs(P - Y)
        out[name] = {"R2": 1 - ((P - Y) ** 2).sum(axis=1) / sst,
                     "typical miss": np.exp(np.median(miss, axis=1)),
                     "within 2x": (miss <= np.log(2)).mean(axis=1)}
    return out


def ci(a):
    lo, hi = np.percentile(a, [2.5, 97.5])
    return lo, hi


# ================================================================ PART 1: films without a budget
print("\n" + "=" * 78 + "\nPART 1. Do the films without a budget differ from the ones we kept?\n" + "=" * 78)
d = everything.copy()
d["missing"] = 1 - d["has_budget"]
d["gross_m"] = d["domestic_gross_adj"] / 1e6
d["era"] = pd.cut(d["release_year"], [1999, 2009, 2019, 2021, 2025], labels=["2000-09", "2010-19", "2020-21", "2022-25"])
print(f"\n{int(d.missing.sum())} of {len(d)} wide releases ({d.missing.mean():.1%}) have no budget.")

by_year = d.groupby("release_year")["missing"].agg(["sum", "mean"]).rename(columns={"sum": "no budget", "mean": "share"})
by_era = d.groupby("era", observed=True)["missing"].agg(["size", "sum", "mean"]).rename(
    columns={"size": "films", "sum": "no budget", "mean": "share"})
print("\nShare of films without a budget, by era:")
print(by_era.round(3).to_string())
chi = stats.chi2_contingency(pd.crosstab(d["era"], d["missing"]))
print(f"chi-square test of era vs missing: chi2 = {chi[0]:.1f}, p = {chi[1]:.3g}")
by_year.to_csv(OUT / "missing_budget_by_year.csv")

rows = []
def add(label, a, b):
    rows.append({"measure": label, "with budget": a, "no budget": b})
w, n = d[d.missing == 0], d[d.missing == 1]
add("films", len(w), len(n))
add("median gross, millions of 2025 dollars", w.gross_m.median(), n.gross_m.median())
add("mean ln gross", w.log_gross_adj.mean(), n.log_gross_adj.mean())
add("median runtime (min)", w.runtime_min.median(), n.runtime_min.median())
for c, lab in [("is_big_six", "share from a big-six studio"), ("is_sequel", "share that are sequels"),
               ("mpaa_R", "share rated R"), ("genre_Drama", "share Drama"), ("genre_Horror", "share Horror"),
               ("genre_Animation", "share Animation"), ("genre_Comedy", "share Comedy")]:
    add(lab, w[c].mean(), n[c].mean())
comp = pd.DataFrame(rows)
print("\nFilms with and without a budget:")
print(comp.round(3).to_string(index=False))
comp.to_csv(OUT / "missing_budget_comparison.csv", index=False)

mw = stats.mannwhitneyu(w.log_gross_adj, n.log_gross_adj)
print(f"\nMann-Whitney on ln gross, all years: p = {mw.pvalue:.3g}")
for era in ["2000-09", "2010-19", "2022-25"]:
    a, b = w[w.era == era].log_gross_adj, n[n.era == era].log_gross_adj
    print(f"  {era}: {len(b)} no-budget films, median gross ${np.exp(b.median())/1e6:.1f}M vs ${np.exp(a.median())/1e6:.1f}M "
          f"with budget; Mann-Whitney p = {stats.mannwhitneyu(a, b).pvalue:.3g}")

# Can the other columns predict which films lack a budget? Then does gross add anything beyond them?
other = [f for f in features if f not in budget_cols] + ["release_year"]
cv = StratifiedKFold(5, shuffle=True, random_state=0)
def miss_model(cols):
    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000))
    return pipe, cross_val_predict(pipe, d[cols], d["missing"], cv=cv, method="predict_proba")[:, 1]
pipe_x, p_x = miss_model(other)
pipe_xy, p_xy = miss_model(other + ["log_gross_adj"])
auc_x, auc_xy = roc_auc_score(d.missing, p_x), roc_auc_score(d.missing, p_xy)
print(f"\nPredicting 'no budget' from features: AUC = {auc_x:.3f} (0.5 = no signal); adding ln gross: AUC = {auc_xy:.3f}")
pipe_x.fit(d[other], d["missing"])
coef = pd.Series(pipe_x[-1].coef_[0], index=other).sort_values(key=abs, ascending=False).head(8)
print("Largest standardized coefficients for 'no budget':\n" + coef.round(2).to_string())
coef.to_csv(OUT / "missing_budget_predictors.csv", header=["standardized coefficient"])

# Sensitivity 1: weight the budget-known test films by 1 / P(budget known | other columns).
p_known = 1 - p_x
weights = pd.Series(1 / np.clip(p_known, 0.5, 1), index=d.index)
weights = weights.loc[test.index]
def wmetrics(y, p, wt):
    wt = wt / wt.sum()
    miss = np.abs(p - y)
    order = np.argsort(miss)
    cum = np.cumsum(wt[order])
    return {"R2": 1 - (wt * (p - y) ** 2).sum() / (wt * (y - (wt * y).sum()) ** 2).sum(),
            "typical miss": float(np.exp(miss[order][np.searchsorted(cum, 0.5)])),
            "within 2x": float((wt * (miss <= np.log(2))).sum())}

# Sensitivity 2: models that never look at budget, trained and scored on ALL wide releases.
no_budget_features = [f for f in features if f not in budget_cols]
all_train = everything[everything.release_year <= 2019]
all_test = everything[everything.release_year >= 2022]
hasb = all_test["has_budget"].values == 1
print(f"\nBudget-free models, trained on all {len(all_train)} films from 2000-2019 and scored on all {len(all_test)} "
      f"from 2022-2025 ({int((~hasb).sum())} of them have no budget):")
rows = []
for name in MODELS:
    p = fit_predict(name, no_budget_features, all_train, all_test)
    y = all_test["log_gross_adj"].values
    a, b = metrics(y[hasb], p[hasb]), metrics(y[~hasb], p[~hasb])
    rows.append({"model": name, "R2 (budget known)": a["R2"], "R2 (no budget)": b["R2"],
                 "typical miss (known)": a["typical miss"], "typical miss (none)": b["typical miss"],
                 "within 2x (known)": a["within 2x"], "within 2x (none)": b["within 2x"]})
sens = pd.DataFrame(rows)
print(sens.round(3).to_string(index=False))
sens.to_csv(OUT / "missing_budget_budget_free_models.csv", index=False)

# Main models, plain vs reweighted by how likely a film was to have a recorded budget
preds_main = {m: fit_predict(m, features, train, test) for m in MODELS}
preds_main["baseline"] = np.full(len(test), y_train.mean())
rows = []
for name, p in preds_main.items():
    plain, wtd = metrics(y_test, p), wmetrics(y_test, p, weights.values)
    rows.append({"model": name, "R2": plain["R2"], "R2 reweighted": wtd["R2"],
                 "within 2x": plain["within 2x"], "within 2x reweighted": wtd["within 2x"]})
rew = pd.DataFrame(rows)
print(f"\nTest scores of the main models, plain vs reweighted for missing budgets "
      f"(weights range {weights.min():.2f}-{weights.max():.2f}):")
print(rew.round(3).to_string(index=False))
rew.to_csv(OUT / "missing_budget_reweighted_scores.csv", index=False)

# ================================================================ PART 2: uncertainty
print("\n" + "=" * 78 + "\nPART 2. How certain are the differences between models?\n" + "=" * 78)
rng = np.random.default_rng(0)
idx = rng.integers(0, len(test), size=(N_BOOT, len(test)))
bm = boot_metrics(y_test, preds_main, idx)
order = ["baseline", "linear", "ridge", "forest", "xgboost"]
rows = []
for name in order:
    pt = metrics(y_test, preds_main[name])
    row = {"model": name}
    for k in ["R2", "typical miss", "within 2x"]:
        lo, hi = ci(bm[name][k])
        row[k] = pt[k]; row[k + " lo"] = lo; row[k + " hi"] = hi
    rows.append(row)
tab = pd.DataFrame(rows)
print(f"\nTest scores with 95% bootstrap intervals ({N_BOOT} resamples of the {len(test)} test films):")
print(tab.round(3).to_string(index=False))
tab.to_csv(OUT / "bootstrap_scores.csv", index=False)

pairs = [("ridge", "linear"), ("forest", "linear"), ("xgboost", "linear"), ("xgboost", "forest"),
         ("forest", "ridge"), ("xgboost", "ridge"), ("linear", "baseline"), ("xgboost", "baseline")]
rows = []
for a, b in pairs:
    row = {"comparison": f"{a} - {b}"}
    for k in ["R2", "typical miss", "within 2x"]:
        pt = metrics(y_test, preds_main[a])[k] - metrics(y_test, preds_main[b])[k]
        lo, hi = ci(bm[a][k] - bm[b][k])
        row[k] = pt; row[k + " lo"] = lo; row[k + " hi"] = hi
    ok_a = np.abs(preds_main[a] - y_test) <= np.log(2)
    ok_b = np.abs(preds_main[b] - y_test) <= np.log(2)
    only_a, only_b = int((ok_a & ~ok_b).sum()), int((~ok_a & ok_b).sum())
    row["films only a within 2x"], row["films only b within 2x"] = only_a, only_b
    row["McNemar p"] = stats.binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    rows.append(row)
diff = pd.DataFrame(rows)
print("\nPaired differences (positive R2 / within-2x = first model better; negative typical miss = first better):")
print(diff.round(3).to_string(index=False))
diff.to_csv(OUT / "bootstrap_differences.csv", index=False)

print(f"\nRandom-seed noise: refit the forest and XGBoost with {N_SEEDS} different seeds, score on the same test films:")
rows = []
for name in ["forest", "xgboost"]:
    for seed in range(N_SEEDS):
        pt = metrics(y_test, fit_predict(name, features, train, test, seed))
        rows.append({"model": name, "seed": seed, **pt})
seeds = pd.DataFrame(rows)
seed_summary = seeds.groupby("model")[["R2", "typical miss", "within 2x"]].agg(["mean", "min", "max"])
print(seed_summary.round(3).to_string())
seeds.to_csv(OUT / "seed_variation.csv", index=False)

# ================================================================ PART 3: what matters besides budget
print("\n" + "=" * 78 + "\nPART 3. What matters besides budget?\n" + "=" * 78)
learners = ["ridge", "forest", "xgboost"]
other_groups = [g for g in by_group if g != "budget"]
full_pred = {m: preds_main[m] for m in learners}
base_r2 = {m: r2_score(y_test, full_pred[m]) for m in learners}

# (a) Shuffle a whole group of columns at once (keeps related columns together)
print("\n(a) Drop in test R2 when one whole group is shuffled (mean of 20 shuffles):")
fitted = {m: make(m).fit(train[features], train["log_gross_adj"]) for m in learners}
prng = np.random.default_rng(1)
rows = []
for m in learners:
    for g, cols in by_group.items():
        drops = []
        for _ in range(20):
            shuffled = test[features].copy()
            perm = prng.permutation(len(test))
            shuffled[cols] = test[cols].values[perm]
            drops.append(base_r2[m] - r2_score(y_test, fitted[m].predict(shuffled)))
        rows.append({"model": m, "group": g, "R2 drop": np.mean(drops), "sd": np.std(drops)})
perm_tab = pd.DataFrame(rows)
print(perm_tab.pivot(index="group", columns="model", values="R2 drop").round(3)[learners].loc[list(by_group)].to_string())
perm_tab.to_csv(OUT / "group_permutation_importance.csv", index=False)

# (b) Refit without a group, and refit with budget plus one group
def r2_diff_ci(p_a, p_b):
    """95% interval for R2(a) - R2(b) on the same resampled test films."""
    res = boot_metrics(y_test, {"a": p_a, "b": p_b}, idx)
    return ci(res["a"]["R2"] - res["b"]["R2"])

print("\n(b) Refit without one group, and refit with budget plus one group (test R2; 95% interval on the change):")
rows = []
for m in learners:
    budget_only = fit_predict(m, budget_cols, train, test)
    rows.append({"model": m, "setting": "all 56 features", "R2": base_r2[m], "change": 0.0, "lo": np.nan, "hi": np.nan})
    lo, hi = r2_diff_ci(budget_only, full_pred[m])
    rows.append({"model": m, "setting": "budget only", "R2": r2_score(y_test, budget_only),
                 "change": r2_score(y_test, budget_only) - base_r2[m], "lo": lo, "hi": hi})
    for g in by_group:
        cols = [f for f in features if f not in by_group[g]]
        p = fit_predict(m, cols, train, test)
        lo, hi = r2_diff_ci(p, full_pred[m])
        rows.append({"model": m, "setting": f"without {g}", "R2": r2_score(y_test, p),
                     "change": r2_score(y_test, p) - base_r2[m], "lo": lo, "hi": hi})
    for g in other_groups:
        p = fit_predict(m, budget_cols + by_group[g], train, test)
        lo, hi = r2_diff_ci(p, budget_only)
        rows.append({"model": m, "setting": f"budget + {g}", "R2": r2_score(y_test, p),
                     "change": r2_score(y_test, p) - r2_score(y_test, budget_only), "lo": lo, "hi": hi})
abl = pd.DataFrame(rows)
for m in learners:
    print(f"\n{m}:")
    print(abl[abl.model == m].drop(columns="model").round(3).to_string(index=False))
abl.to_csv(OUT / "ablations.csv", index=False)

# (c) Individual features once budget is removed
print("\n(c) Most important single features in models that never see budget (drop in test R2 when shuffled):")
rows = []
for m in ["forest", "xgboost"]:
    nb = make(m).fit(train[no_budget_features], train["log_gross_adj"])
    base = r2_score(y_test, nb.predict(test[no_budget_features]))
    imp = {}
    for f in no_budget_features:
        drops = []
        for _ in range(10):
            shuffled = test[no_budget_features].copy()
            shuffled[f] = prng.permutation(shuffled[f].values)
            drops.append(base - r2_score(y_test, nb.predict(shuffled)))
        imp[f] = np.mean(drops)
    s = pd.Series(imp).sort_values(ascending=False)
    print(f"\n{m} without budget: test R2 = {base:.3f}")
    print(s.head(8).round(3).to_string())
    rows.append(pd.DataFrame({"model": m, "feature": s.index, "R2 drop": s.values, "R2 without budget": base}))
pd.concat(rows).to_csv(OUT / "importance_without_budget.csv", index=False)

print("\nDone. Tables are in reports/tables/.")
