import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# Synthetic data: two separate customer clusters (churned / not churned) are simulated
rng = np.random.default_rng(11)
cluster_one = rng.normal(loc=0, scale=1, size=(150, 10))
cluster_two = rng.normal(loc=4, scale=1, size=(150, 10))
full_data = np.vstack([cluster_one, cluster_two])
labels = np.array([0] * 150 + [1] * 150)  # 0: did not churn, 1: churned

# Scaling: a shared preprocessing step for t-SNE and PCA
scaler = StandardScaler()
scaled_data = scaler.fit_transform(full_data)

# 1) Project to 2 dimensions with PCA
pca_projection = PCA(n_components=2, random_state=42).fit_transform(scaled_data)

# 2) Project to 2 dimensions with t-SNE - perplexity controls the neighborhood width
tsne_projection = TSNE(
    n_components=2, perplexity=30, random_state=42, init="pca"
).fit_transform(scaled_data)

# 3) Visual comparison: two side-by-side subplots
figure, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].scatter(pca_projection[:, 0], pca_projection[:, 1], c=labels, cmap="coolwarm")
axes[0].set_title("PCA - 2D Projection")

axes[1].scatter(tsne_projection[:, 0], tsne_projection[:, 1], c=labels, cmap="coolwarm")
axes[1].set_title("t-SNE - 2D Projection (perplexity=30)")

plt.tight_layout()
plt.savefig("pca_tsne_comparison.png")
print("Chart saved: pca_tsne_comparison.png")
