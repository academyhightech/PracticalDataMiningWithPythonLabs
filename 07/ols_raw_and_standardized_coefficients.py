# ols_raw_and_standardized_coefficients.py
# OLS on Telco billing data: raw and standardized coefficients, R², and adjusted R²

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def find_dataset(file_name: str, max_depth_to_search: int = 6) -> Path:
    candidate_dir = Path.cwd()
    for _ in range(max_depth_to_search):
        candidate_path = candidate_dir / "datasets" / file_name
        if candidate_path.exists():
            return candidate_path
        candidate_dir = candidate_dir.parent
    raise FileNotFoundError(f"'{file_name}' was not found under datasets/.")

df = pd.read_csv(find_dataset("telco_billing_regression.csv"))
numeric_cols = ["DataUsageGB", "CallMinutes", "NumServices", "tenure"]
categorical_cols = ["Contract", "InternetService"]
X = df[numeric_cols + categorical_cols]
y = df["MonthlyCharges"]
print(f"Number of observations: {len(df)}, target mean: {y.mean():.2f} TL, std: {y.std():.2f} TL")

def build_pipeline(scale_numeric):
    numeric_step = StandardScaler() if scale_numeric else "passthrough"
    pre = ColumnTransformer([
        ("num", numeric_step, numeric_cols),
        ("cat", OneHotEncoder(drop="first", sparse_output=False), categorical_cols),
    ])
    return Pipeline([("pre", pre), ("ols", LinearRegression())])

raw_model = build_pipeline(scale_numeric=False).fit(X, y)
std_model = build_pipeline(scale_numeric=True).fit(X, y)
names = [n.split("__", 1)[1] for n in raw_model.named_steps["pre"].get_feature_names_out()]
table = pd.DataFrame({
    "raw coefficient": raw_model.named_steps["ols"].coef_,
    "std. coefficient": std_model.named_steps["ols"].coef_,
}, index=names).round(2)
print(f"Intercept (raw model): {raw_model.named_steps['ols'].intercept_:.2f} TL")
print(table.to_string())

pred = raw_model.predict(X)
r2 = r2_score(y, pred)
n, p = len(y), len(names)
adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)
print(f"R² = {r2:.4f}, adjusted R² = {adj_r2:.4f}, RMSE = {root_mean_squared_error(y, pred):.2f} TL")
print("Do the two models' predictions match:", np.allclose(pred, std_model.predict(X)))
# Output:
# Number of observations: 1500, target mean: 240.90 TL, std: 115.69 TL
# Intercept (raw model): 73.87 TL
#                              raw coefficient  std. coefficient
# DataUsageGB                         6.22        101.77
# CallMinutes                         0.05          5.67
# NumServices                         7.76         14.13
# tenure                             -0.77        -16.00
# Contract_One year                 -24.87        -24.87
# Contract_Two year                 -43.39        -43.39
# InternetService_Fiber optic        53.24         53.24
# InternetService_No                 21.84         21.84
# R² = 0.8695, adjusted R² = 0.8688, RMSE = 41.77 TL
# Do the two models' predictions match: True
