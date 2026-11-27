import pathlib

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBRegressor
except ImportError:
    raise SystemExit("xgboost is not installed. Run:  python -m pip install xgboost")

films = pd.read_csv("data/processed/features.csv")
films = films[films["has_budget"] == 1]
features = list(pd.read_csv("data/processed/feature_groups.csv")["feature"])
train = films[films["release_year"] <= 2019]
test = films[films["release_year"] >= 2022].copy()
y_train, y_test = train["log_gross_adj"], test["log_gross_adj"]

scaled = lambda reg: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), reg)
models = {"linear": scaled(LinearRegression()),
          "ridge": scaled(Ridge(alpha=10)),
          "random forest": make_pipeline(SimpleImputer(strategy="median"),
                                         RandomForestRegressor(n_estimators=300, max_depth=12, min_samples_leaf=3,
                                                               n_jobs=-1, random_state=0)),
          "xgboost": XGBRegressor(n_estimators=167, learning_rate=0.05, max_depth=6, subsample=0.8,
                                  colsample_bytree=0.8, random_state=0)}
for name, model in models.items():
    test[f"err_{name}"] = model.fit(train[features], y_train).predict(test[features]) - y_test   # + = predicted too high
test["err_baseline"] = y_train.mean() - y_test

LINES = []


def say(text=""):
    print(text)
    LINES.append(str(text))


def typical_miss(e):
    return float(np.exp(np.median(np.abs(e))))


def bias(e):
    return float(np.exp(np.mean(e)))        # geometric: 1.30 = predicts 30% too high on average


say("1. TYPICAL MISS BY TEST YEAR (x; 2.0 = off by a factor of 2)")
by_year = test.groupby("release_year").apply(
    lambda d: pd.Series({"films": len(d), **{n: typical_miss(d[f"err_{n}"])
                                             for n in ["baseline", "linear", "ridge", "random forest", "xgboost"]}}),
    include_groups=False)
say(by_year.round(2).to_string())

say("\n2. BIAS BY YEAR, xgboost (average predicted / actual gross; above 1 = predicts too high)")
say(test.groupby("release_year")["err_xgboost"].apply(bias).round(2).to_string())
say(f"all test films: {bias(test['err_xgboost']):.2f}")

say("\n3. BY BUDGET BAND, xgboost")
bands = pd.cut(np.exp(test["log_budget_adj"]) / 1e6, [0, 20, 60, 150, 10000],
               labels=["under $20M", "$20-60M", "$60-150M", "over $150M"])
band_table = test.groupby(bands, observed=True).apply(
    lambda d: pd.Series({"films": len(d), "typical miss (x)": typical_miss(d["err_xgboost"]),
                         "bias (pred/actual)": bias(d["err_xgboost"])}), include_groups=False)
say(band_table.round(2).to_string())

test["predicted_$M"] = np.exp(test["log_gross_adj"] + test["err_xgboost"]) / 1e6
test["actual_$M"] = np.exp(test["log_gross_adj"]) / 1e6
test["budget_$M"] = np.exp(test["log_budget_adj"]) / 1e6
cols = ["title", "release_year", "budget_$M", "predicted_$M", "actual_$M"]
say("\n4a. OVER-PREDICTED MOST, xgboost (predicted far above actual)")
say(test.nlargest(10, "err_xgboost")[cols].round(1).to_string(index=False))
say("\n4b. UNDER-PREDICTED MOST, xgboost (actual far above predicted)")
say(test.nsmallest(10, "err_xgboost")[cols].round(1).to_string(index=False))

pathlib.Path("reports").mkdir(exist_ok=True)
pathlib.Path("reports/error_analysis.txt").write_text("\n".join(LINES), encoding="utf-8")
print("\nwrote reports/error_analysis.txt")
