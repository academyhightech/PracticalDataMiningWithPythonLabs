import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit

days = np.arange(56)
orders = 40 + 2 * days + np.array([0, 1, 0, 2, 5, 12, 8])[days % 7]
X, y = orders[:-7, None], orders[7:]
cv = TimeSeriesSplit(n_splits=3, test_size=7, gap=6)
for train, test in cv.split(X):
    assert train[-1] + 7 <= test[0]
    fitted = LinearRegression().fit(X[train], y[train])
    baseline = np.abs(y[test] - X[test, 0]).mean()
    error = np.abs(y[test] - fitted.predict(X[test])).mean()
    print(test[0] + 7, round(float(baseline), 2), round(float(error), 2))
