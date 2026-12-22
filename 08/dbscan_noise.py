# File: dbscan_noise.py
# Purpose: compare K-Means and DBSCAN on crescent-shaped data with scattered outliers,
# and see how DBSCAN separates noise
import numpy as np
from sklearn.datasets import make_moons
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, adjusted_rand_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Two interlocking crescents (200 points) + 10 outliers uniformly scattered around the crescents
moonData, trueLabels = make_moons(n_samples=200, noise=0.08, random_state=42)
lowerBound = moonData.min(axis=0) - 0.15
upperBound = moonData.max(axis=0) + 0.15
outlierPoints = np.random.RandomState(7).uniform(lowerBound, upperBound, size=(10, 2))
full_data = np.vstack([moonData, outlierPoints])
scaled_data = StandardScaler().fit_transform(full_data)

# Clustering with K-Means (the scenario expected to fail)
kmeansModel = KMeans(n_clusters=2, n_init=10, random_state=42)
kmeansLabels = kmeansModel.fit_predict(scaled_data)

# Clustering with DBSCAN (density-based, assumes no cluster shape)
dbscanModel = DBSCAN(eps=0.3, min_samples=5)
dbscanLabels = dbscanModel.fit_predict(scaled_data)

# Count point types: core, border (in a cluster but not core), noise (-1)
isCore = np.zeros(len(scaled_data), dtype=bool)
isCore[dbscanModel.core_sample_indices_] = True
isNoise = dbscanLabels == -1
clusterCount = len(set(dbscanLabels)) - (1 if isNoise.any() else 0)
print(f"DBSCAN cluster count: {clusterCount}")
print(f"Core: {isCore.sum()}, border: {(~isCore & ~isNoise).sum()}, "
      f"noise: {isNoise.sum()}")
print("Of the 10 outlier points, classified as noise:", int(isNoise[200:].sum()))

# Do Silhouette (label-free) and ARI (against the true crescent labels) say the same thing?
silKmeans = silhouette_score(scaled_data, kmeansLabels)
silDbscan = silhouette_score(scaled_data[~isNoise], dbscanLabels[~isNoise])
ariKmeans = adjusted_rand_score(trueLabels, kmeansLabels[:200])
ariDbscan = adjusted_rand_score(trueLabels, dbscanLabels[:200])
print(f"Silhouette  K-Means: {silKmeans:.3f}  DBSCAN (noise excluded): {silDbscan:.3f}")
print(f"ARI         K-Means: {ariKmeans:.3f}  DBSCAN: {ariDbscan:.3f}")
# Output: DBSCAN cluster count: 2
# Output: Core: 191, border: 8, noise: 11
# Output: Of the 10 outlier points, classified as noise: 5
# Output: Silhouette  K-Means: 0.487  DBSCAN (noise excluded): 0.385
# Output: ARI         K-Means: 0.446  DBSCAN: 0.942

# Visualize both results side by side (noise shown as gray × in DBSCAN)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].scatter(scaled_data[:, 0], scaled_data[:, 1],
                c=kmeansLabels, cmap="viridis")
axes[0].set_title("K-Means (k=2): the crescents are split by a straight boundary")
axes[1].scatter(scaled_data[~isNoise, 0], scaled_data[~isNoise, 1],
                c=dbscanLabels[~isNoise], cmap="viridis")
axes[1].scatter(scaled_data[isNoise, 0], scaled_data[isNoise, 1],
                c="gray", marker="x", s=60, label="Noise (-1)")
axes[1].set_title("DBSCAN (eps=0.3, min_samples=5): crescents and noise")
axes[1].legend(loc="lower left")
plt.savefig("kmeans_vs_dbscan.png", dpi=200, bbox_inches="tight")
