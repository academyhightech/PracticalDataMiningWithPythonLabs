# File: 07_10_anomali_tespiti.py
# Purpose: compare DBSCAN noise with LocalOutlierFactor and IsolationForest
import numpy as np
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.neighbors import LocalOutlierFactor
from sklearn.ensemble import IsolationForest

# Data from the DBSCAN example: 200 crescent points + 10 outliers (indices 200-209)
hilalVerisi, _ = make_moons(n_samples=200, noise=0.08, random_state=42)
altSinir = hilalVerisi.min(axis=0) - 0.15
ustSinir = hilalVerisi.max(axis=0) + 0.15
aykiriNoktalar = np.random.RandomState(7).uniform(altSinir, ustSinir, size=(10, 2))
tumVeri = np.vstack([hilalVerisi, aykiriNoktalar])
olceklenmisVeri = StandardScaler().fit_transform(tumVeri)

# All three methods mark "outliers" with -1; we give LOF and IsolationForest
# the same flag budget that DBSCAN found (5%, about 11 points)
isaretler = {
    "DBSCAN noise": DBSCAN(eps=0.3, min_samples=5).fit_predict(olceklenmisVeri),
    "LocalOutlierFactor": LocalOutlierFactor(
        n_neighbors=10, contamination=0.05).fit_predict(olceklenmisVeri),
    "IsolationForest": IsolationForest(
        contamination=0.05, random_state=42).fit_predict(olceklenmisVeri),
}
for yontem, etiket in isaretler.items():
    aykiriMi = etiket == -1
    yakalanan = (np.flatnonzero(aykiriMi[200:])).tolist()
    print(f"{yontem:<19} flagged: {aykiriMi.sum():>2}, "
          f"caught of 10 outliers: {len(yakalanan)} {yakalanan}")
