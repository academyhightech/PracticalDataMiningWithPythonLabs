# File: anomaly_detection.py
# Purpose: compare DBSCAN noise with LocalOutlierFactor and IsolationForest
import numpy as np
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.neighbors import LocalOutlierFactor
from sklearn.ensemble import IsolationForest

# Data from the DBSCAN example: 200 crescent points + 10 outliers (indices 200-209)
moonData, _ = make_moons(n_samples=200, noise=0.08, random_state=42)
lowerBound = moonData.min(axis=0) - 0.15
upperBound = moonData.max(axis=0) + 0.15
outlierPoints = np.random.RandomState(7).uniform(lowerBound, upperBound, size=(10, 2))
full_data = np.vstack([moonData, outlierPoints])
scaled_data = StandardScaler().fit_transform(full_data)

# All three methods mark "outliers" with -1; we give LOF and IsolationForest
# the same flag budget that DBSCAN found (5%, about 11 points)
flags = {
    "DBSCAN noise": DBSCAN(eps=0.3, min_samples=5).fit_predict(scaled_data),
    "LocalOutlierFactor": LocalOutlierFactor(
        n_neighbors=10, contamination=0.05).fit_predict(scaled_data),
    "IsolationForest": IsolationForest(
        contamination=0.05, random_state=42).fit_predict(scaled_data),
}
for method, labels in flags.items():
    isOutlier = labels == -1
    caught = (np.flatnonzero(isOutlier[200:])).tolist()
    print(f"{method:<19} flagged: {isOutlier.sum():>2}, "
          f"caught of 10 outliers: {len(caught)} {caught}")
