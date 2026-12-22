# File: manual_kmeans_verification.py
# Purpose: verify the manual six-point K-Means round with scikit-learn
import numpy as np
from sklearn.cluster import KMeans

points = np.array([[1, 1], [2, 1], [1, 2], [5, 4], [6, 5], [5, 6]], dtype=float)
initialCenters = np.array([[1, 1], [2, 1]], dtype=float)  # P1 and P2 as the initial centroids

model = KMeans(n_clusters=2, init=initialCenters, n_init=1).fit(points)
print("Labels:", model.labels_.tolist())
print("Centers:", model.cluster_centers_.round(3).tolist())
print(f"Inertia: {model.inertia_:.3f}, iterations: {model.n_iter_}")
