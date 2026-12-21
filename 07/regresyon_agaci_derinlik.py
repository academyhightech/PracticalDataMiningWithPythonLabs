# regresyon_agaci_derinlik.py
# Step-shaped prediction of a regression tree and the relationship between depth and overfitting

import numpy as np
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.tree import DecisionTreeRegressor, export_text

# Small synthetic dataset: the bill rises curvilinearly as data usage (GB) increases
rng = np.random.default_rng(42)
usage = rng.uniform(0, 50, size=150)
charges = 100 + 8 * np.sqrt(usage) + 0.06 * usage**2 + rng.normal(0, 14, size=150)
X_train, X_test, y_train, y_test = train_test_split(
    usage.reshape(-1, 1), charges, test_size=0.3, random_state=42)

# Depth 2: at most four leaves, i.e., a four-step prediction function
shallow = DecisionTreeRegressor(max_depth=2, random_state=42).fit(X_train, y_train)
print(export_text(shallow, feature_names=["usage_gb"], decimals=1))

# As depth increases, training error falls; CV and test error rise after a point
print("depth  leaves  train RMSE  CV RMSE  test RMSE")
for depth in [1, 2, 3, 4, 6, 8, None]:
    tree = DecisionTreeRegressor(max_depth=depth, random_state=42).fit(X_train, y_train)
    cv_rmse = -cross_val_score(DecisionTreeRegressor(max_depth=depth, random_state=42),
                               X_train, y_train, cv=5,
                               scoring="neg_root_mean_squared_error").mean()
    train_rmse = root_mean_squared_error(y_train, tree.predict(X_train))
    test_rmse = root_mean_squared_error(y_test, tree.predict(X_test))
    print(f"{str(depth):>8}  {tree.get_n_leaves():6d}  {train_rmse:11.1f}  {cv_rmse:7.1f}  {test_rmse:9.1f}")

# The tree does not go outside the data range: above 50 GB, the prediction stays at the last step
for gb in [10, 40, 50, 80]:
    print(f"{gb} GB -> {shallow.predict([[gb]])[0]:.1f} TL")
# Output:
# |--- usage_gb <= 29.5
# |   |--- usage_gb <= 15.1
# |   |   |--- value: [120.5]
# |   |--- usage_gb >  15.1
# |   |   |--- value: [169.7]
# |--- usage_gb >  29.5
# |   |--- usage_gb <= 38.5
# |   |   |--- value: [215.4]
# |   |--- usage_gb >  38.5
# |   |   |--- value: [269.6]
#
# depth  leaves  train RMSE  CV RMSE  test RMSE
#        1       2         31.4     34.2       33.1
#        2       4         18.2     22.6       19.0
#        3       8         12.5     18.1       16.3
#        4      16         11.0     18.0       17.8
#        6      50          6.7     19.8       19.9
#        8      83          3.3     20.6       20.5
#     None     105          0.0     20.6       20.8
# 10 GB -> 120.5 TL
# 40 GB -> 269.6 TL
# 50 GB -> 269.6 TL
# 80 GB -> 269.6 TL
