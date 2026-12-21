# ceza_olcek_duyarliligi.py
# What does the Ridge penalty do on the raw scale and on the standardized scale with the same alpha?

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def veri_yolunu_bul(dosya_adi: str, en_fazla_derinlik: int = 6) -> Path:
    aday = Path.cwd()
    for _ in range(en_fazla_derinlik):
        olasi_yol = aday / "datasets" / dosya_adi
        if olasi_yol.exists():
            return olasi_yol
        aday = aday.parent
    raise FileNotFoundError(f"'{dosya_adi}' was not found under datasets/.")

df = pd.read_csv(veri_yolunu_bul("telco_fatura_regresyon.csv"))
numeric_cols = ["DataUsageGB", "CallMinutes", "NumServices", "tenure"]
categorical_cols = ["Contract", "InternetService"]
X = df[numeric_cols + categorical_cols]
y = df["MonthlyCharges"]

def fit_coefs(estimator, scale):
    numeric_step = StandardScaler() if scale else "passthrough"
    pre = ColumnTransformer([
        ("num", numeric_step, numeric_cols),
        ("cat", OneHotEncoder(drop="first", sparse_output=False), categorical_cols),
    ])
    pipe = Pipeline([("pre", pre), ("model", estimator)]).fit(X, y)
    return pipe.named_steps["model"].coef_

names = ["DataUsageGB", "CallMinutes", "NumServices", "tenure",
         "Contract_One year", "Contract_Two year", "Fiber optic", "No internet"]
alpha = 1000
rows = {}
for scale in (False, True):
    ols = fit_coefs(LinearRegression(), scale)
    ridge = fit_coefs(Ridge(alpha=alpha), scale)
    rows["standardized" if scale else "raw scale"] = (1 - ridge / ols) * 100
print(f"alpha = {alpha}: shrinkage relative to OLS coefficient (%)")
# Dummy columns are identical on both scales; only the four numeric columns are printed for comparison
print(pd.DataFrame(rows, index=names).iloc[:4].round(0).astype(int).to_string())
# Output:
# alpha = 1000: shrinkage relative to OLS coefficient (%)
#              raw scale  standardized
# DataUsageGB          0            42
# CallMinutes         25            41
# NumServices         68            90
# tenure              56            92
