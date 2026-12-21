# File: 07_01_kmeans_temel.py
# Purpose: Basic use of the K-Means clustering algorithm on the Iris dataset
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Load the Iris dataset (only two features selected for visualization)
irisVerisi = load_iris()
ozellikMatrisi = irisVerisi.data[:, [0, 2]]  # sepal length, petal length

# Standardize the features: K-Means is distance-based, so scale matters
olcekleyici = StandardScaler()
olceklenmisVeri = olcekleyici.fit_transform(ozellikMatrisi)

# Train the K-Means model with k=3 (chosen because Iris has 3 known species)
kmeansModeli = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=42)
kumeEtiketleri = kmeansModeli.fit_predict(olceklenmisVeri)

# Print the center points and label distribution
print("Cluster centers (in standardized space):")
print(kmeansModeli.cluster_centers_)
kumeBoylari = {
    int(k): int((kumeEtiketleri == k).sum()) for k in sorted(set(kumeEtiketleri))
}
print("Points per cluster:", kumeBoylari)
print(f"Inertia: {kmeansModeli.inertia_:.2f}")
# Output: Cluster centers (in standardized space):
# [[ 1.22961906  1.02844019]
#  [-1.01511749 -1.22865676]
#  [ 0.03665519  0.41744409]]
# Output: Points per cluster: {0: 43, 1: 54, 2: 53}
# Output: Inertia: 43.03

# Visualize the result
plt.scatter(
    olceklenmisVeri[:, 0], olceklenmisVeri[:, 1], c=kumeEtiketleri, cmap="viridis"
)
plt.scatter(kmeansModeli.cluster_centers_[:, 0], kmeansModeli.cluster_centers_[:, 1],
            c="red", marker="X", s=200, label="Centers")
plt.xlabel("Sepal length (standardized)")
plt.ylabel("Petal length (standardized)")
plt.legend()
plt.title("K-Means clustering result (k=3)")
plt.savefig("kmeans_sonuc.png", dpi=200, bbox_inches="tight")
