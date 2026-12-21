import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Synthetic customer data: 500 customers, 12 numeric features
rastgeleUretici = np.random.default_rng(7)
temelSinyal = rastgeleUretici.normal(size=(500, 3))
# Mix the base signal to generate correlated features
karisimMatrisi = rastgeleUretici.normal(size=(3, 12))
ozniteliklerHam = temelSinyal @ karisimMatrisi + rastgeleUretici.normal(
    scale=0.5, size=(500, 12)
)

# 1) Scaling: PCA is sensitive to scale differences; standardize if units differ
olcekleyici = StandardScaler()
ozniteliklerOlcekli = olcekleyici.fit_transform(ozniteliklerHam)

# 2) Apply PCA: all components are kept so the variance distribution is visible
pcaModeli = PCA(random_state=42)
bilesenler = pcaModeli.fit_transform(ozniteliklerOlcekli)

# Explained variance ratio corresponding to the eigenvalues
aciklananVaryansOrani = pcaModeli.explained_variance_ratio_
kumulatifVaryans = np.cumsum(aciklananVaryansOrani)

print("Explained variance ratio of the first 5 components:")
print(np.round(aciklananVaryansOrani[:5], 3))
# Output: [0.441 0.31  0.188 0.02  0.012]

print(
    "Shape of the eigenvectors (number of components x number of features):",
    pcaModeli.components_.shape,
)
# Output: Shape of the eigenvectors (number of components x number of features): (12, 12)

# 3) Visualization: cumulative curve of explained variance
plt.figure(figsize=(7, 4))
plt.plot(range(1, 13), kumulatifVaryans, marker="o")
plt.axhline(y=0.90, color="red", linestyle="--", label="90% threshold")
plt.xlabel("Number of components")
plt.ylabel("Cumulative explained variance")
plt.title("PCA - Cumulative Explained Variance Ratio")
plt.legend()
plt.tight_layout()
plt.savefig("pca_aciklanan_varyans.png")
