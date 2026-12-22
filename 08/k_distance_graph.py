# File: k_distance_graph.py
# Purpose: choose the DBSCAN eps value with a k-distance graph
import numpy as np
from sklearn.datasets import make_moons
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Data from the DBSCAN example: 200 crescent points + 10 outliers, scaled
moonData, _ = make_moons(n_samples=200, noise=0.08, random_state=42)
lowerBound = moonData.min(axis=0) - 0.15
upperBound = moonData.max(axis=0) + 0.15
outlierPoints = np.random.RandomState(7).uniform(lowerBound, upperBound, size=(10, 2))
full_data = np.vstack([moonData, outlierPoints])
scaled_data = StandardScaler().fit_transform(full_data)

# Consistent with min_samples=5: each point's distance to its 5th nearest neighbor.
# When kneighbors() is queried on the training data, the point itself counts as the first neighbor
# (distance 0), which matches DBSCAN's definition of min_samples.
minSamples = 5
neighbors = NearestNeighbors(n_neighbors=minSamples).fit(scaled_data)
distances, _ = neighbors.kneighbors(scaled_data)
kDistances = np.sort(distances[:, -1])

print("First neighbor distance (the point itself):", distances[0, 0])
for percentile in (50, 90, 95, 100):
    print(f"{percentile}th percentile: {np.percentile(kDistances, percentile):.3f}")
# If eps=0.3 is chosen, points whose 5th neighbor is farther than 0.3 cannot be core
print("Points that cannot be core with eps=0.3:", int((kDistances > 0.3).sum()))

plt.plot(kDistances)
plt.axhline(y=0.3, color="red", linestyle="--", label="eps = 0.3")
plt.xlabel("Points (sorted by distance to 5th neighbor)")
plt.ylabel("Distance to 5th nearest neighbor")
plt.title("k-distance graph (min_samples=5)")
plt.legend()
plt.savefig("k_distance_graph.png", dpi=200, bbox_inches="tight")
