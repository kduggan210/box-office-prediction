import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBRegressor
except ImportError:
    raise SystemExit("xgboost is not installed. Run:  python -m pip install xgboost")

films = pd.read_csv("data/processed/features.csv")
films = films[films["has_budget"] == 1]
features = list(pd.read_csv("data/processed/feature_groups.csv")["feature"])

time_train = films[films["release_year"] <= 2019]
time_test = films[films["release_year"] >= 2022]
pool = pd.concat([time_train, time_test])                # the same films, mixed together
N_TEST, REPEATS = len(time_test), 5
print(f"{len(time_train)} training films, {N_TEST} test films, {REPEATS} random splits")


def score(y_true, y_pred):
    miss = np.abs(y_pred - y_true)
    return {"R2": r2_score(y_true, y_pred),
            "typical miss (x)": float(np.exp(np.median(miss))),
            "within 2x": float(np.mean(miss <= np.log(2)))}


def models():
    scaled = lambda reg: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), reg)
    return {"linear": scaled(LinearRegression()),
            "ridge (alpha = 10)": scaled(Ridge(alpha=10)),
            "random forest": make_pipeline(SimpleImputer(strategy="median"),
                                           RandomForestRegressor(n_estimators=300, max_depth=12, min_samples_leaf=3,
                                                                 n_jobs=-1, random_state=0)),
            "xgboost": XGBRegressor(n_estimators=167, learning_rate=0.05, max_depth=6, subsample=0.8,
                                    colsample_bytree=0.8, random_state=0)}


def evaluate(train, test):
    y_train, y_test = train["log_gross_adj"], test["log_gross_adj"]
    out = {"always guess the average": score(y_test, np.full(len(test), y_train.mean()))}
    for name, model in models().items():
        out[name] = score(y_test, model.fit(train[features], y_train).predict(test[features]))
    return pd.DataFrame(out).T


time_result = evaluate(time_train, time_test)

random_runs = []
for seed in range(REPEATS):
    test = pool.sample(n=N_TEST, random_state=seed)
    random_runs.append(evaluate(pool.drop(test.index), test))
random_result = sum(random_runs) / REPEATS                 # average of the random splits

print("\nTIME split (train 2000-2019, test 2022-2025):")
print(time_result.round(3).to_string())
print(f"\nRANDOM split (average of {REPEATS}; same sizes, films from every year in both parts):")
print(random_result.round(3).to_string())
gain = (random_result - time_result).round(3)
print("\nRandom minus time (positive R2 / within-2x = the models look better when the market does not change;")
print("negative typical miss = smaller miss):")
print(gain.to_string())
