# ols_normal_equations.py
# Solve the normal equations by hand and with scikit-learn on a small five-observation example

import numpy as np
from sklearn.linear_model import LinearRegression

# Five customers: monthly data usage (GB) and monthly bill (TL)
usage_gb = np.array([2.0, 4.0, 6.0, 8.0, 10.0])
charges = np.array([150.0, 170.0, 175.0, 200.0, 215.0])

# Design matrix: the first column is made of 1s for the intercept
X = np.column_stack([np.ones_like(usage_gb), usage_gb])
xtx = X.T @ X
xty = X.T @ charges
print("X'X =", xtx.tolist())
print("X'y =", xty.tolist())

# Normal equations: (X'X) beta = X'y
beta = np.linalg.solve(xtx, xty)
print(f"Intercept = {beta[0]:.1f}, slope = {beta[1]:.1f}")

# Fitted values, residuals, and sums of squares
fitted = X @ beta
residuals = charges - fitted
rss = float((residuals**2).sum())
tss = float(((charges - charges.mean())**2).sum())
r2 = 1 - rss / tss
n, p = len(charges), 1
adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)
print("Residuals:", (residuals.round(1) + 0.0).tolist())
print(f"RSS = {rss:.1f}, TSS = {tss:.1f}")
print(f"R² = {r2:.4f}, adjusted R² = {adj_r2:.4f}")

# scikit-learn gives the same result
model = LinearRegression().fit(usage_gb.reshape(-1, 1), charges)
print(f"sklearn: intercept = {model.intercept_:.1f}, slope = {model.coef_[0]:.1f}")

# Synthetic 40-customer data from Figure 7.1: RSS, RMSE, and R²
rng = np.random.default_rng(42)
usage_40 = rng.uniform(2, 48, size=40)
charges_40 = 120 + 3.0 * usage_40 + rng.normal(0, 22, size=40)
fit_40 = LinearRegression().fit(usage_40.reshape(-1, 1), charges_40)
resid_40 = charges_40 - fit_40.predict(usage_40.reshape(-1, 1))
print(f"Figure 7.1: bill = {fit_40.intercept_:.1f} + {fit_40.coef_[0]:.2f} x GB")
print(f"RSS = {(resid_40**2).sum():.0f}, RMSE = {np.sqrt((resid_40**2).mean()):.1f} TL, "
      f"R² = {fit_40.score(usage_40.reshape(-1, 1), charges_40):.2f}")
# Output:
# X'X = [[5.0, 30.0], [30.0, 220.0]]
# X'y = [910.0, 5780.0]
# Intercept = 134.0, slope = 8.0
# Residuals: [0.0, 4.0, -7.0, 2.0, 1.0]
# RSS = 70.0, TSS = 2630.0
# R² = 0.9734, adjusted R² = 0.9645
# sklearn: intercept = 134.0, slope = 8.0
# Figure 7.1: bill = 127.7 + 2.72 x GB
# RSS = 9504, RMSE = 15.4 TL, R² = 0.84
