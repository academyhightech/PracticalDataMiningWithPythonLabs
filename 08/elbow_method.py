# File: elbow_method.py
# Goal: compute inertia for different values of k and visualize the elbow point
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

irisData = load_iris()
scaler = StandardScaler()
scaled_data = scaler.fit_transform(irisData.data)

# Collect inertia values for k=1 through k=10
inertiaList = []
kRange = range(1, 11)
for k_value in kRange:
    # Train a separate KMeans model for each k
    tempModel = KMeans(n_clusters=k_value, n_init=10, random_state=42)
    tempModel.fit(scaled_data)
    inertiaList.append(tempModel.inertia_)

# Also store the results as a dictionary (for reporting, rounded to one decimal)
inertiaByK = {k: round(v, 1) for k, v in zip(kRange, inertiaList)}
print("k -> inertia values:", inertiaByK)
# How much does inertia drop when moving from one k to the next?
drops = [round(inertiaList[i] - inertiaList[i + 1], 1) for i in range(9)]
print("Successive drops (1→2, 2→3, ...):", drops)
# Output: k -> inertia values: {1: 600.0, 2: 222.4, 3: 139.8, 4: 114.1,
# 5: 90.9, 6: 81.5, 7: 72.6, 8: 62.5, 9: 55.1, 10: 47.4}
# Output: Successive drops (1→2, 2→3, ...): [377.6, 82.5, 25.7, 23.2, 9.4,
# 8.9, 10.1, 7.4, 7.7]

# Plot the elbow curve
plt.plot(kRange, inertiaList, marker="o")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia (within-cluster sum of squares)")
plt.title("Choosing k with the elbow method")
plt.axvline(x=3, color="red", linestyle="--", label="Estimated elbow point")
plt.legend()
plt.savefig("elbow_plot.png", dpi=200, bbox_inches="tight")
