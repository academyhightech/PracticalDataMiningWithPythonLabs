# billing_regression_miniapp.py
# End-to-end regression for the Telco monthly bill: compare models with CV, open the test set once

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor

def find_dataset(file_name: str, max_depth_to_search: int = 6) -> Path:
    candidate_dir = Path.cwd()
    for _ in range(max_depth_to_search):
        candidate_path = candidate_dir / "datasets" / file_name
        if candidate_path.exists():
            return candidate_path
        candidate_dir = candidate_dir.parent
    raise FileNotFoundError(f"'{file_name}' was not found under datasets/.")

SEED = 42
NUMERIC = ["DataUsageGB", "CallMinutes", "NumServices", "tenure"]
CATEGORICAL = ["Contract", "InternetService"]
ONE_HOT = ("cat", OneHotEncoder(drop="first", sparse_output=False), CATEGORICAL)

def linear_preprocessor():
    return ColumnTransformer([("num", StandardScaler(), NUMERIC), ONE_HOT])

def poly_preprocessor():
    # The curvature comes from data usage: x and x² are generated only for DataUsageGB
    usage_poly = Pipeline([("poly", PolynomialFeatures(2, include_bias=False)),
                           ("scale", StandardScaler())])
    others = [c for c in NUMERIC if c != "DataUsageGB"]
    return ColumnTransformer([("usage", usage_poly, ["DataUsageGB"]),
                              ("num", StandardScaler(), others), ONE_HOT])

def build_models():
    alphas = np.logspace(-2, 4, 40)
    inner = KFold(n_splits=5, shuffle=True, random_state=SEED)
    def search(model, parameter, values):
        pipe = Pipeline([("pre", linear_preprocessor()), ("m", model)])
        return GridSearchCV(pipe, {"m__" + parameter: values}, cv=inner,
                            scoring="neg_mean_squared_error")

    return {
        "OLS": Pipeline([("pre", linear_preprocessor()), ("m", LinearRegression())]),
        "Ridge": search(Ridge(), "alpha", alphas),
        "Lasso": search(Lasso(max_iter=50000), "alpha", alphas),
        "Regression tree": search(DecisionTreeRegressor(random_state=SEED),
                                  "max_depth", [3, 4, 5, 6]),
        "OLS + GB²": Pipeline([("pre", poly_preprocessor()), ("m", LinearRegression())]),
    }

def main():
    df = pd.read_csv(find_dataset("telco_billing_regression.csv"))
    X, y = df[NUMERIC + CATEGORICAL], df["MonthlyCharges"]
    # 1) The external test set is held out up front and not used until selection is complete
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
    print(f"Development: {len(X_dev)} observations, external test: {len(X_test)} observations")

    # 2) Candidate models are compared only on development data using 5-fold CV
    kfold = KFold(n_splits=5, shuffle=True, random_state=SEED)
    models = build_models()
    cv_rmse = {}
    for name, model in models.items():
        scores = -cross_val_score(model, X_dev, y_dev, cv=kfold,
                                  scoring="neg_root_mean_squared_error")
        cv_rmse[name] = scores.mean()
        print(f"{name:16s} CV RMSE = {scores.mean():6.2f} TL (std {scores.std(ddof=1):.2f})")

    # 3) The model with the lowest CV RMSE is refit on the full development data
    best_name = min(cv_rmse, key=cv_rmse.get)
    best = models[best_name].fit(X_dev, y_dev)
    print(f"Selected model: {best_name}")

    # 4) The external test set is opened only once
    pred = best.predict(X_test)
    print(f"External test: RMSE = {root_mean_squared_error(y_test, pred):.2f} TL, "
          f"MAE = {mean_absolute_error(y_test, pred):.2f} TL, R² = {r2_score(y_test, pred):.3f}")

    # 5) Residual analysis: are the problems resolved in the selected model?
    fitted_dev = best.predict(X_dev)
    residuals = y_dev.to_numpy() - fitted_dev
    quartile = pd.qcut(fitted_dev, 4, labels=False)
    sd = [residuals[quartile == q].std() for q in range(4)]
    print("Residual std (fitted-value quartiles):", ", ".join(f"{s:.1f}" for s in sd))
    usage_bins = pd.cut(X_dev["DataUsageGB"], [-0.1, 10, 20, 30, 40, 70])
    print("Mean residual per bin (TL):",
          ", ".join(f"{v:.1f}" for v in pd.Series(residuals).groupby(usage_bins.to_numpy(), observed=True).mean()))
    print(f"Skewness = {stats.skew(residuals):.3f}, excess kurtosis = {stats.kurtosis(residuals):.3f}")

    # 6) Once curvature is removed, the coefficient interpretation also changes: the coefficient for customers without internet
    for name in ["OLS", "OLS + GB²"]:
        fitted_model = models[name].fit(X_dev, y_dev)
        feature_names = fitted_model.named_steps["pre"].get_feature_names_out()
        coef = fitted_model.named_steps["m"].coef_[list(feature_names).index("cat__InternetService_No")]
        print(f"{name:10s} InternetService_No coefficient: {coef:+.2f} TL (relative to DSL)")

if __name__ == "__main__":
    main()
