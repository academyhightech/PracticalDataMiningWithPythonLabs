# residual_analysis.py
# Examine OLS residuals numerically: homoscedasticity, curvature, normality, VIF, and influential observations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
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
y = df["MonthlyCharges"].to_numpy()

pre = ColumnTransformer([
    ("num", StandardScaler(), numeric_cols),
    ("cat", OneHotEncoder(drop="first", sparse_output=False), categorical_cols),
])
model = Pipeline([("pre", pre), ("ols", LinearRegression())]).fit(X, y)
fitted = model.predict(X)
residuals = y - fitted
names = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]

# 1) Homoscedasticity: does the residual spread grow with the fitted value?
quartile = pd.qcut(fitted, 4, labels=False)
sd_by_q = [residuals[quartile == q].std() for q in range(4)]
print("Residual std (fitted-value quartiles):", ", ".join(f"{s:.1f}" for s in sd_by_q))
print(f"Top / bottom quartile ratio: {sd_by_q[3] / sd_by_q[0]:.2f}")

# 2) Linearity: mean residual within DataUsageGB bins
bins = pd.cut(df["DataUsageGB"], [-0.1, 10, 20, 30, 40, 70])
print("Mean residual per bin (TL):")
print(pd.Series(residuals).groupby(bins, observed=True).mean().round(1).to_string())

# 3) Normality: skewness, excess kurtosis, and correlation with the Q–Q line
(_, _), (_, _, qq_r) = stats.probplot(residuals, dist="norm")
print(f"Skewness = {stats.skew(residuals):.3f}, excess kurtosis = {stats.kurtosis(residuals):.3f}, Q–Q r = {qq_r:.4f}")

# 4) Multicollinearity: predict each feature from the others by regression
Z = pre.transform(X)
for j, name in enumerate(names):
    others = np.delete(Z, j, axis=1)
    r2_j = LinearRegression().fit(others, Z[:, j]).score(others, Z[:, j])
    if 1 / (1 - r2_j) > 2:
        print(f"VIF {name}: {1 / (1 - r2_j):.2f}")
print(f"Correlation of tenure with NumServices: {df['tenure'].corr(df['NumServices']):.3f}")

# How do the raw coefficient and standard error of one member of the pair change when the other is removed?
dummies = pd.get_dummies(df[categorical_cols], drop_first=True, dtype=float)
raw = pd.concat([df[numeric_cols], dummies], axis=1)

def coef_and_se(columns, target):
    A = np.column_stack([np.ones(len(raw)), raw[columns].to_numpy()])
    beta = np.linalg.solve(A.T @ A, A.T @ y)
    res = y - A @ beta
    se = np.sqrt(res @ res / (len(y) - A.shape[1]) * np.diag(np.linalg.inv(A.T @ A)))
    pos = columns.index(target) + 1
    return beta[pos], se[pos]

all_cols = list(raw.columns)
for target, other in [("NumServices", "tenure"), ("tenure", "NumServices")]:
    full = coef_and_se(all_cols, target)
    reduced = coef_and_se([c for c in all_cols if c != other], target)
    print(f"{target}: with all columns {full[0]:.2f} (SE {full[1]:.2f}); "
          f"with {other} removed {reduced[0]:.2f} (SE {reduced[1]:.2f})")

# 5) Outlier: residual of the most expensive bill, with leverage and Cook's distance
design = np.column_stack([np.ones(len(Z)), Z])
leverage = np.diag(design @ np.linalg.inv(design.T @ design) @ design.T)
n, p = design.shape
s2 = (residuals**2).sum() / (n - p)
student = residuals / np.sqrt(s2 * (1 - leverage))
cook = student**2 / p * leverage / (1 - leverage)
i = int(np.argmax(y))
print(f"Most expensive bill: {y[i]:.2f} TL, fitted {fitted[i]:.2f} TL, residual {residuals[i]:.1f} TL")
print(f"Standardized residual = {student[i]:.2f}, leverage = {leverage[i]:.4f} (mean {p / n:.4f}), Cook = {cook[i]:.3f}")
print(f"Number of observations with |standardized residual| > 3: {(np.abs(student) > 3).sum()}")
# Output:
# Residual std (fitted-value quartiles): 25.7, 33.2, 38.0, 60.2
# Top / bottom quartile ratio: 2.34
# Mean residual per bin (TL):
# DataUsageGB
# (-0.1, 10.0]     8.5
# (10.0, 20.0]     4.3
# (20.0, 30.0]   -10.9
# (30.0, 40.0]   -15.6
# (40.0, 70.0]    11.9
# Skewness = 0.525, excess kurtosis = 2.985, Q–Q r = 0.9837
# VIF NumServices: 10.56
# VIF tenure: 10.55
# Correlation of tenure with NumServices: 0.951
# NumServices: with all columns 7.76 (SE 1.93); with tenure removed -0.60 (SE 0.60)
# tenure: with all columns -0.77 (SE 0.17); with NumServices removed -0.12 (SE 0.05)
# Most expensive bill: 838.16 TL, fitted 578.61 TL, residual 259.5 TL
# Standardized residual = 6.23, leverage = 0.0126 (mean 0.0060), Cook = 0.055
# Number of observations with |standardized residual| > 3: 20
