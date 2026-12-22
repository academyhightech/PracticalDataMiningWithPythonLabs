import numpy as np
from sklearn.decomposition import PCA

# Synthetic high-dimensional data with 5000 customers and 60 features
rng = np.random.default_rng(42)
high_dimensional_data = rng.normal(size=(5000, 60))

print("Shape before reduction:", high_dimensional_data.shape)
# Output: Shape before reduction: (5000, 60)

# The number of components is selected automatically to retain 90% of the variance
reducer = PCA(n_components=0.90, random_state=42)
reduced_data = reducer.fit_transform(high_dimensional_data)

print("Shape after reduction:", reduced_data.shape)
# Output: Shape after reduction: (5000, 53)
