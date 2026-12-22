# File: n_init_effect.py
# Purpose: to show that a bad start leaves K-Means at a local optimum, and
# how trying multiple starts with n_init resolves this
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Data from the first example: two features (sepal length, petal length), scaled
scaled_data = StandardScaler().fit_transform(load_iris().data[:, [0, 2]])

# Bad initialization: all three centers were chosen from the small flower group at the bottom
badCenters = scaled_data[[4, 27, 29]]
badModel = KMeans(n_clusters=3, init=badCenters, n_init=1).fit(scaled_data)
print(f"Bad initialization: inertia = {badModel.inertia_:.1f}, "
      f"cluster sizes = {sorted(int((badModel.labels_ == k).sum()) for k in range(3))}")

# n_init=10: ten different k-means++ starts are tried, the lowest inertia is kept
goodModel = KMeans(n_clusters=3, n_init=10, random_state=42).fit(scaled_data)
print(f"n_init=10: inertia = {goodModel.inertia_:.1f}, "
      f"cluster sizes = {sorted(int((goodModel.labels_ == k).sum()) for k in range(3))}")

# Default n_init value of the installed version
print("Default n_init:", KMeans().n_init)
