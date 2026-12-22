import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Synthetic customer data: 500 customers, 12 numeric features
rng = np.random.default_rng(7)
signal = rng.normal(size=(500, 3))
# Mix the base signal to generate correlated features
mixing_matrix = rng.normal(size=(3, 12))
raw_features = signal @ mixing_matrix + rng.normal(
    scale=0.5, size=(500, 12)
)

# 1) Scaling: PCA is sensitive to scale differences; standardize if units differ
scaler = StandardScaler()
scaled_features = scaler.fit_transform(raw_features)

# 2) Apply PCA: all components are kept so the variance distribution is visible
pca_model = PCA(random_state=42)
components = pca_model.fit_transform(scaled_features)

# Explained variance ratio corresponding to the eigenvalues
explained_variance_ratio = pca_model.explained_variance_ratio_
cumulative_variance = np.cumsum(explained_variance_ratio)

print("Explained variance ratio of the first 5 components:")
print(np.round(explained_variance_ratio[:5], 3))
# Output: [0.441 0.31  0.188 0.02  0.012]

print(
    "Shape of the eigenvectors (number of components x number of features):",
    pca_model.components_.shape,
)
# Output: Shape of the eigenvectors (number of components x number of features): (12, 12)

# 3) Visualization: cumulative curve of explained variance
plt.figure(figsize=(7, 4))
plt.plot(range(1, 13), cumulative_variance, marker="o")
plt.axhline(y=0.90, color="red", linestyle="--", label="90% threshold")
plt.xlabel("Number of components")
plt.ylabel("Cumulative explained variance")
plt.title("PCA - Cumulative Explained Variance Ratio")
plt.legend()
plt.tight_layout()
plt.savefig("pca_explained_variance.png")
