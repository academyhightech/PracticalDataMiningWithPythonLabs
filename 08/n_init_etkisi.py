# File: 07_08_n_init_etkisi.py
# Purpose: to show that a bad start leaves K-Means at a local optimum, and
# how trying multiple starts with n_init resolves this
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Data from the first example: two features (sepal length, petal length), scaled
olceklenmisVeri = StandardScaler().fit_transform(load_iris().data[:, [0, 2]])

# Bad initialization: all three centers were chosen from the small flower group at the bottom
kotuMerkezler = olceklenmisVeri[[4, 27, 29]]
kotuModel = KMeans(n_clusters=3, init=kotuMerkezler, n_init=1).fit(olceklenmisVeri)
print(f"Bad initialization: inertia = {kotuModel.inertia_:.1f}, "
      f"cluster sizes = {sorted(int((kotuModel.labels_ == k).sum()) for k in range(3))}")

# n_init=10: ten different k-means++ starts are tried, the lowest inertia is kept
iyiModel = KMeans(n_clusters=3, n_init=10, random_state=42).fit(olceklenmisVeri)
print(f"n_init=10: inertia = {iyiModel.inertia_:.1f}, "
      f"cluster sizes = {sorted(int((iyiModel.labels_ == k).sum()) for k in range(3))}")

# Default n_init value of the installed version
print("Default n_init:", KMeans().n_init)
