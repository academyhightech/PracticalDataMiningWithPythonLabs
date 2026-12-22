# File: hierarchical_dendrogram.py
# Purpose: draw the hierarchical clustering result as a dendrogram and choose a cut threshold
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from sklearn.cluster import AgglomerativeClustering
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

irisData = load_iris()
scaled_data = StandardScaler().fit_transform(irisData.data)

# Compute the hierarchical merge matrix using Ward linkage
mergeMatrix = linkage(scaled_data, method="ward")

# Distances of the last five merges: the widest gap between them marks the cut point
print("Last five merge distances:", mergeMatrix[-5:, 2].round(2).tolist())

# Draw the dendrogram
plt.figure(figsize=(10, 5))
dendrogram(mergeMatrix, truncate_mode="lastp", p=15)
plt.axhline(y=9, color="red", linestyle="--", label="Cut threshold")
plt.xlabel("Sample clusters")
plt.ylabel("Merge distance")
plt.title("Hierarchical clustering dendrogram")
plt.legend()
plt.savefig("dendrogram.png", dpi=200, bbox_inches="tight")

# Cut at the threshold t=9, which falls in the gap between 8.00 and 12.64
hierarchicalLabels = fcluster(mergeMatrix, t=9, criterion="distance")
print("Number of clusters after cutting:", len(set(hierarchicalLabels)))
print("fcluster cluster sizes:",
      sorted(int((hierarchicalLabels == k).sum())
             for k in set(hierarchicalLabels)))

# Alternatively, get the same result directly with AgglomerativeClustering
aggModel = AgglomerativeClustering(n_clusters=3, linkage="ward")
aggLabels = aggModel.fit_predict(scaled_data)
print("Cluster distribution with AgglomerativeClustering:",
      {int(k): int((aggLabels == k).sum()) for k in sorted(set(aggLabels))})
# Output: Last five merge distances: [4.24, 6.61, 8.0, 12.64, 27.25]
# Output: Number of clusters after cutting: 3
# Output: fcluster cluster sizes: [30, 49, 71]
# Output: Cluster distribution with AgglomerativeClustering: {0: 71, 1: 49, 2: 30}
