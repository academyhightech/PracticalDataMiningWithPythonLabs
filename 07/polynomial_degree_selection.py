# polynomial_degree_selection.py
# Select the polynomial degree with repeated cross-validation and the "one standard error" rule

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import RepeatedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

# Small synthetic dataset: the true relationship is a sine wave with noise added
rng = np.random.default_rng(42)
x = np.sort(rng.uniform(0, 1, size=30))
y = np.sin(2 * np.pi * x) + rng.normal(0, 0.3, size=30)
X = x.reshape(-1, 1)

def poly_pipeline(degree):
    # Scaling comes after the polynomial terms: x, x², x³ differ greatly in magnitude
    return make_pipeline(
        PolynomialFeatures(degree, include_bias=False),
        StandardScaler(),
        LinearRegression(),
    )

cv = RepeatedKFold(n_splits=5, n_repeats=20, random_state=42)
results = {}
for degree in range(1, 16):
    scores = -cross_val_score(poly_pipeline(degree), X, y, cv=cv,
                              scoring="neg_root_mean_squared_error")
    train_rmse = root_mean_squared_error(y, poly_pipeline(degree).fit(X, y).predict(X))
    # Std of the 100 fold RMSEs / √5: repetitions are not independent, so 5 folds are treated as the effective sample
    results[degree] = (scores.mean(), scores.std(ddof=1) / np.sqrt(5), train_rmse)

print("degree  CV RMSE   SE   training RMSE")
for degree in [1, 2, 3, 4, 5, 8, 12, 15]:
    cv_rmse, se, train_rmse = results[degree]
    print(f"{degree:6d}  {cv_rmse:7.3f}  {se:5.3f}  {train_rmse:7.3f}")

best = min(results, key=lambda d: results[d][0])
threshold = results[best][0] + results[best][1]
chosen = min(d for d in results if results[d][0] <= threshold)
print(f"Smallest CV RMSE: degree {best} ({results[best][0]:.3f}); threshold (smallest + 1 SE) = {threshold:.3f}")
print(f"Lowest degree selected by the 1-SE rule: {chosen}")
# Output:
# degree  CV RMSE   SE   training RMSE
#      1    0.485  0.050    0.460
#      2    0.516  0.052    0.452
#      3    0.289  0.044    0.235
#      4    0.306  0.049    0.229
#      5    0.325  0.053    0.225
#      8    0.385  0.150    0.195
#     12    0.390  0.261    0.171
#     15    0.585  0.693    0.187
# Smallest CV RMSE: degree 3 (0.289); threshold (smallest + 1 SE) = 0.333
# Lowest degree selected by the 1-SE rule: 3
