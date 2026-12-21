# File: 07_05_dbscan_gurultu.py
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
hilalVerisi, gercekEtiketler = make_moons(n_samples=200, noise=0.08, random_state=42)
altSinir = hilalVerisi.min(axis=0) - 0.15
ustSinir = hilalVerisi.max(axis=0) + 0.15
aykiriNoktalar = np.random.RandomState(7).uniform(altSinir, ustSinir, size=(10, 2))
tumVeri = np.vstack([hilalVerisi, aykiriNoktalar])
olceklenmisVeri = StandardScaler().fit_transform(tumVeri)

# Clustering with K-Means (the scenario expected to fail)
kmeansModeli = KMeans(n_clusters=2, n_init=10, random_state=42)
kmeansEtiketleri = kmeansModeli.fit_predict(olceklenmisVeri)

# Clustering with DBSCAN (density-based, assumes no cluster shape)
dbscanModeli = DBSCAN(eps=0.3, min_samples=5)
dbscanEtiketleri = dbscanModeli.fit_predict(olceklenmisVeri)

# Count point types: core, border (in a cluster but not core), noise (-1)
cekirdekMi = np.zeros(len(olceklenmisVeri), dtype=bool)
cekirdekMi[dbscanModeli.core_sample_indices_] = True
gurultuMu = dbscanEtiketleri == -1
kumeSayisi = len(set(dbscanEtiketleri)) - (1 if gurultuMu.any() else 0)
print(f"DBSCAN cluster count: {kumeSayisi}")
print(f"Core: {cekirdekMi.sum()}, border: {(~cekirdekMi & ~gurultuMu).sum()}, "
      f"noise: {gurultuMu.sum()}")
print("Of the 10 outlier points, classified as noise:", int(gurultuMu[200:].sum()))

# Do Silhouette (label-free) and ARI (against the true crescent labels) say the same thing?
silKmeans = silhouette_score(olceklenmisVeri, kmeansEtiketleri)
silDbscan = silhouette_score(olceklenmisVeri[~gurultuMu], dbscanEtiketleri[~gurultuMu])
ariKmeans = adjusted_rand_score(gercekEtiketler, kmeansEtiketleri[:200])
ariDbscan = adjusted_rand_score(gercekEtiketler, dbscanEtiketleri[:200])
print(f"Silhouette  K-Means: {silKmeans:.3f}  DBSCAN (noise excluded): {silDbscan:.3f}")
print(f"ARI         K-Means: {ariKmeans:.3f}  DBSCAN: {ariDbscan:.3f}")
# Output: DBSCAN cluster count: 2
# Output: Core: 191, border: 8, noise: 11
# Output: Of the 10 outlier points, classified as noise: 5
# Output: Silhouette  K-Means: 0.487  DBSCAN (noise excluded): 0.385
# Output: ARI         K-Means: 0.446  DBSCAN: 0.942

# Visualize both results side by side (noise shown as gray × in DBSCAN)
sekil, eksenler = plt.subplots(1, 2, figsize=(12, 5))
eksenler[0].scatter(olceklenmisVeri[:, 0], olceklenmisVeri[:, 1],
                    c=kmeansEtiketleri, cmap="viridis")
eksenler[0].set_title("K-Means (k=2): the crescents are split by a straight boundary")
eksenler[1].scatter(olceklenmisVeri[~gurultuMu, 0], olceklenmisVeri[~gurultuMu, 1],
                    c=dbscanEtiketleri[~gurultuMu], cmap="viridis")
eksenler[1].scatter(olceklenmisVeri[gurultuMu, 0], olceklenmisVeri[gurultuMu, 1],
                    c="gray", marker="x", s=60, label="Noise (-1)")
eksenler[1].set_title("DBSCAN (eps=0.3, min_samples=5): crescents and noise")
eksenler[1].legend(loc="lower left")
plt.savefig("kmeans_vs_dbscan.png", dpi=200, bbox_inches="tight")
