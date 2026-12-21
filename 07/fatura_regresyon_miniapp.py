# fatura_regresyon_miniapp.py
# End-to-end regression for the Telco monthly bill: compare models with CV, open the test set once

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor

def veri_yolunu_bul(dosya_adi: str, en_fazla_derinlik: int = 6) -> Path:
    aday = Path.cwd()
    for _ in range(en_fazla_derinlik):
        olasi_yol = aday / "datasets" / dosya_adi
        if olasi_yol.exists():
            return olasi_yol
        aday = aday.parent
    raise FileNotFoundError(f"'{dosya_adi}' was not found under datasets/.")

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
    tree_search = GridSearchCV(DecisionTreeRegressor(random_state=SEED),
                               {"max_depth": [3, 4, 5, 6]}, cv=inner,
                               scoring="neg_root_mean_squared_error")
    return {
        "OLS": Pipeline([("pre", linear_preprocessor()), ("m", LinearRegression())]),
        "Ridge (RidgeCV)": Pipeline([("pre", linear_preprocessor()),
                                     ("m", RidgeCV(alphas=alphas, scoring="neg_mean_squared_error"))]),
        "Lasso (LassoCV)": Pipeline([("pre", linear_preprocessor()),
                                     ("m", LassoCV(cv=inner, random_state=SEED, max_iter=50000))]),
        "Regression tree": Pipeline([("pre", linear_preprocessor()), ("m", tree_search)]),
        "OLS + GB²": Pipeline([("pre", poly_preprocessor()), ("m", LinearRegression())]),
    }

def main():
    df = pd.read_csv(veri_yolunu_bul("telco_fatura_regresyon.csv"))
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
# Output:
# Development: 1200 observations, external test: 300 observations
# OLS              CV RMSE =  42.16 TL (std 1.28)
# Ridge (RidgeCV)  CV RMSE =  42.16 TL (std 1.28)
# Lasso (LassoCV)  CV RMSE =  42.18 TL (std 1.25)
# Regression tree  CV RMSE =  45.55 TL (std 1.10)
# OLS + GB²        CV RMSE =  38.43 TL (std 1.31)
# Selected model: OLS + GB²
# External test: RMSE = 34.64 TL, MAE = 26.32 TL, R² = 0.915
# Residual std (fitted-value quartiles): 20.3, 30.1, 39.0, 54.1
# Mean residual per bin (TL): -0.3, -1.0, 2.0, 2.8, -4.3
# Skewness = -0.009, excess kurtosis = 2.135
# OLS        InternetService_No coefficient: +19.26 TL (relative to DSL)
# OLS + GB²  InternetService_No coefficient: -32.87 TL (relative to DSL)
