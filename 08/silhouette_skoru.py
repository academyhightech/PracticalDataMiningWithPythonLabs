# File: 07_03_silhouette_skoru.py
# Purpose: compute the silhouette score for different k values and compare
# it with the elbow result
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

irisVerisi = load_iris()
olceklenmisVeri = StandardScaler().fit_transform(irisVerisi.data)

# Compute silhouette scores for k=2 to k=8 (undefined for k=1)
silhouetteSonuclari = {}
for kDegeri in range(2, 9):
    model = KMeans(n_clusters=kDegeri, n_init=10, random_state=42)
    kumeEtiketleri = model.fit_predict(olceklenmisVeri)
    ortalamaSkor = silhouette_score(olceklenmisVeri, kumeEtiketleri)
    silhouetteSonuclari[kDegeri] = round(float(ortalamaSkor), 4)

print("k -> mean silhouette score:", silhouetteSonuclari)

# Automatically select the best k
enIyiK = max(silhouetteSonuclari, key=silhouetteSonuclari.get)
print(f"Suggested k by silhouette score: {enIyiK}")

# Examine per-point scores for k=3 (the elbow method had suggested k=3)
modelK3 = KMeans(n_clusters=3, n_init=10, random_state=42)
etiketlerK3 = modelK3.fit_predict(olceklenmisVeri)
noktaBazliSkorlar = silhouette_samples(olceklenmisVeri, etiketlerK3)
print("Minimum point score for k=3:", round(float(noktaBazliSkorlar.min()), 4))
print("Number of points with negative score for k=3:", int((noktaBazliSkorlar < 0).sum()))
# Output: k -> mean silhouette score: {2: 0.5818, 3: 0.4599, 4: 0.3869,
# 5: 0.3459, 6: 0.3171, 7: 0.3202, 8: 0.3387}
# Output: Suggested k by silhouette score: 2
# Output: Minimum point score for k=3: -0.0249
# Output: Number of points with negative score for k=3: 2

# Plot the silhouette curve
plt.plot(list(silhouetteSonuclari), list(silhouetteSonuclari.values()), marker="o")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Mean silhouette score")
plt.title("Mean silhouette score by k")
plt.savefig("silhouette_grafigi.png", dpi=200, bbox_inches="tight")
