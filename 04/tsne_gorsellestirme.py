import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# Synthetic data: two separate customer clusters (churned / not churned) are simulated
rastgeleUretici = np.random.default_rng(11)
kume1 = rastgeleUretici.normal(loc=0, scale=1, size=(150, 10))
kume2 = rastgeleUretici.normal(loc=4, scale=1, size=(150, 10))
tumVeri = np.vstack([kume1, kume2])
etiketler = np.array([0] * 150 + [1] * 150)  # 0: did not churn, 1: churned

# Scaling: a shared preprocessing step for t-SNE and PCA
olcekleyici = StandardScaler()
veriOlcekli = olcekleyici.fit_transform(tumVeri)

# 1) Project to 2 dimensions with PCA
pcaIzdusum = PCA(n_components=2, random_state=42).fit_transform(veriOlcekli)

# 2) Project to 2 dimensions with t-SNE - perplexity controls the neighborhood width
tsneIzdusum = TSNE(
    n_components=2, perplexity=30, random_state=42, init="pca"
).fit_transform(veriOlcekli)

# 3) Visual comparison: two side-by-side subplots
sekil, eksenler = plt.subplots(1, 2, figsize=(12, 5))

eksenler[0].scatter(pcaIzdusum[:, 0], pcaIzdusum[:, 1], c=etiketler, cmap="coolwarm")
eksenler[0].set_title("PCA - 2D Projection")

eksenler[1].scatter(tsneIzdusum[:, 0], tsneIzdusum[:, 1], c=etiketler, cmap="coolwarm")
eksenler[1].set_title("t-SNE - 2D Projection (perplexity=30)")

plt.tight_layout()
plt.savefig("pca_tsne_karsilastirma.png")
print("Chart saved: pca_tsne_karsilastirma.png")
