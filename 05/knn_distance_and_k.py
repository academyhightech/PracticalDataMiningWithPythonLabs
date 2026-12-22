import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

np.random.seed(11)
sample_count = 250
contract_months = np.random.randint(1, 60, sample_count)
monthly_bill = np.random.uniform(20, 150, sample_count)
churn_label = (
    (contract_months < 15).astype(int) + (monthly_bill > 100).astype(int) >= 1
).astype(int)
feature_matrix = np.column_stack([contract_months, monthly_bill])

X_train, X_test, y_train, y_test = train_test_split(
    feature_matrix, churn_label, test_size=0.3, random_state=11
)

# Because k-NN is distance-based, the features are brought to the same scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# We compare accuracy across different k values and distance metrics
k_values = [1, 3, 5, 9, 15]
for k in k_values:
    model_euclidean = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
    model_euclidean.fit(X_train_scaled, y_train)
    accuracy_euclidean = accuracy_score(y_test, model_euclidean.predict(X_test_scaled))

    model_manhattan = KNeighborsClassifier(n_neighbors=k, metric="manhattan")
    model_manhattan.fit(X_train_scaled, y_train)
    accuracy_manhattan = accuracy_score(y_test, model_manhattan.predict(X_test_scaled))

    print(
        f"k={k:2d} | Euclidean accuracy: {accuracy_euclidean:.3f} | "
        f"Manhattan accuracy: {accuracy_manhattan:.3f}"
    )
# Output: k= 1 | Euclidean accuracy: 0.893 | Manhattan accuracy: 0.893
# Output: k= 3 | Euclidean accuracy: 0.947 | Manhattan accuracy: 0.947
# Output: k= 5 | Euclidean accuracy: 0.933 | Manhattan accuracy: 0.947
# Output: k= 9 | Euclidean accuracy: 0.893 | Manhattan accuracy: 0.920
# Output: k=15 | Euclidean accuracy: 0.907 | Manhattan accuracy: 0.920
