# File: 07_09_k_uzaklik_grafigi.py
# Purpose: choose the DBSCAN eps value with a k-distance graph
import numpy as np
from sklearn.datasets import make_moons
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Data from the DBSCAN example: 200 crescent points + 10 outliers, scaled
hilalVerisi, _ = make_moons(n_samples=200, noise=0.08, random_state=42)
altSinir = hilalVerisi.min(axis=0) - 0.15
ustSinir = hilalVerisi.max(axis=0) + 0.15
aykiriNoktalar = np.random.RandomState(7).uniform(altSinir, ustSinir, size=(10, 2))
tumVeri = np.vstack([hilalVerisi, aykiriNoktalar])
olceklenmisVeri = StandardScaler().fit_transform(tumVeri)

# Consistent with min_samples=5: each point's distance to its 5th nearest neighbor.
# When kneighbors() is queried on the training data, the point itself counts as the first neighbor
# (distance 0), which matches DBSCAN's definition of min_samples.
minOrneklem = 5
komsuluk = NearestNeighbors(n_neighbors=minOrneklem).fit(olceklenmisVeri)
uzakliklar, _ = komsuluk.kneighbors(olceklenmisVeri)
kUzakliklari = np.sort(uzakliklar[:, -1])

print("First neighbor distance (the point itself):", uzakliklar[0, 0])
for yuzdelik in (50, 90, 95, 100):
    print(f"%{yuzdelik} percentile: {np.percentile(kUzakliklari, yuzdelik):.3f}")
# If eps=0.3 is chosen, points whose 5th neighbor is farther than 0.3 cannot be core
print("Points that cannot be core with eps=0.3:", int((kUzakliklari > 0.3).sum()))

plt.plot(kUzakliklari)
plt.axhline(y=0.3, color="red", linestyle="--", label="eps = 0.3")
plt.xlabel("Points (sorted by distance to 5th neighbor)")
plt.ylabel("Distance to 5th nearest neighbor")
plt.title("k-distance graph (min_samples=5)")
plt.legend()
plt.savefig("k_uzaklik_grafigi.png", dpi=200, bbox_inches="tight")
