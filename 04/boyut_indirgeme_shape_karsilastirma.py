import numpy as np
from sklearn.decomposition import PCA

# Synthetic high-dimensional data with 5000 customers and 60 features
rastgeleUretici = np.random.default_rng(42)
yuksekBoyutluVeri = rastgeleUretici.normal(size=(5000, 60))

print("Shape before reduction:", yuksekBoyutluVeri.shape)
# Output: Shape before reduction: (5000, 60)

# The number of components is selected automatically to retain 90% of the variance
boyutIndirgeyici = PCA(n_components=0.90, random_state=42)
indirgenmisVeri = boyutIndirgeyici.fit_transform(yuksekBoyutluVeri)

print("Shape after reduction:", indirgenmisVeri.shape)
# Output: Shape after reduction: (5000, 53)
