# ridge_lasso_alpha_selection.py
# Choose the penalty coefficient (alpha) with fold-specific preprocessing; feature elimination with lasso

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import (ElasticNet, Lasso, LinearRegression,
                                  Ridge)
from sklearn.model_selection import GridSearchCV, KFold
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
kfold = KFold(n_splits=5, shuffle=True, random_state=42)

def preprocessor():
    # The penalty is scale-sensitive: numeric columns are standardized
    return ColumnTransformer([
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(drop="first", sparse_output=False), categorical_cols),
    ])

def one_se_alpha(alphas, mse_by_fold):
    """The LARGEST alpha whose CV error stays within one standard error of the smallest CV error."""
    mean = mse_by_fold.mean(axis=1)
    se = mse_by_fold.std(axis=1, ddof=1) / np.sqrt(mse_by_fold.shape[1])
    best = int(np.argmin(mean))
    return alphas[best], alphas[mean <= mean[best] + se[best]].max()

def tune(estimator, grid, scoring):
    pipe = Pipeline([("pre", preprocessor()), ("model", estimator)])
    search = GridSearchCV(pipe, {"model__alpha": grid}, cv=kfold, scoring=scoring)
    search.fit(X, y)
    losses = -np.column_stack([search.cv_results_[f"split{k}_test_score"] for k in range(5)])
    return one_se_alpha(grid, losses)

ridge_grid = np.logspace(-1, 4, 60)
ridge_min, ridge_1se = tune(Ridge(), ridge_grid, "neg_mean_squared_error")
ridge_r2, _ = tune(Ridge(), ridge_grid, "r2")
lasso_min, lasso_1se = tune(
    Lasso(max_iter=50000), np.logspace(-2, 2.5, 60), "neg_mean_squared_error"
)
print(f"Ridge (MSE criterion): alpha = {ridge_min:.2f}")
print(f"Ridge (R² criterion): alpha = {ridge_r2:.2f}")
print(f"Ridge 1-SE alpha = {ridge_1se:.2f}")
print(f"Lasso alpha = {lasso_min:.4f}; Lasso 1-SE alpha = {lasso_1se:.2f}")

# Coefficients from different penalties on the same data (per standard deviation for numeric columns; per unit for dummy columns)
names = [n.split("__", 1)[1] for n in preprocessor().fit(X).get_feature_names_out()]
fits = {
    "OLS": LinearRegression(),
    "Ridge CV": Ridge(alpha=ridge_min),
    "Ridge 1-SE": Ridge(alpha=ridge_1se),
    "Lasso CV": Lasso(alpha=lasso_min, max_iter=50000),
    "Lasso 1-SE": Lasso(alpha=lasso_1se, max_iter=50000),
}
coefs = {}
for label, estimator in fits.items():
    fitted = Pipeline([("pre", preprocessor()), ("m", estimator)]).fit(X, y)
    coefs[label] = fitted.named_steps["m"].coef_
table = pd.DataFrame(coefs, index=names).round(2) + 0.0  # 0.00 instead of -0.00
print(table.to_string())
print("Zero-coefficient count:", {k: int((v == 0).sum()) for k, v in coefs.items()})

# Lasso path: the alpha at which each coefficient first becomes zero gives the elimination order
Z = preprocessor().fit_transform(X)
first_zero = {}
for alpha in np.logspace(-2, 2.5, 200):
    coef = Lasso(alpha=alpha, max_iter=50000).fit(Z, y).coef_
    for name, value in zip(names, coef):
        if value == 0 and name not in first_zero:
            first_zero[name] = alpha
print("Lasso elimination order:", " > ".join(f"{n} ({a:.2f})" for n, a in first_zero.items()))

# Elastic net: for the correlated pair (tenure, NumServices), lasso selects one while elastic net keeps both
pair = {}
for label, estimator in {"Lasso": Lasso(alpha=1.0, max_iter=50000),
                         "ElasticNet (l1_ratio=0.5)": ElasticNet(alpha=1.0, l1_ratio=0.5, max_iter=50000)}.items():
    fitted = Pipeline([("pre", preprocessor()), ("m", estimator)]).fit(X, y)
    pair[label] = fitted.named_steps["m"].coef_[[2, 3]]
print((pd.DataFrame(pair, index=["NumServices", "tenure"]).round(2) + 0.0).to_string())
