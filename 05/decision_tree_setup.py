import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Simplified churn dataset: contract_months (months), monthly_bill (TL),
# complaint_count
np.random.seed(42)
sample_count = 200
contract_months = np.random.randint(1, 60, sample_count)
monthly_bill = np.random.uniform(20, 150, sample_count)
complaint_count = np.random.randint(0, 6, sample_count)

# We simulate the churn label with a simple rule: a short contract and
# a high complaint count increase the churn score, and noise is added on top
churn_label = (
    (contract_months < 12).astype(int) * 0.5
    + (complaint_count >= 3).astype(int) * 0.5
    + np.random.normal(0, 0.15, sample_count)
) > 0.5
churn_label = churn_label.astype(int)

feature_matrix = np.column_stack([contract_months, monthly_bill, complaint_count])

# Split the data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(
    feature_matrix, churn_label, test_size=0.25, random_state=42
)

# Build the decision tree; we use the Gini index as the criterion (default)
decision_tree = DecisionTreeClassifier(criterion="gini", max_depth=4, random_state=42)
decision_tree.fit(X_train, y_train)

predictions = decision_tree.predict(X_test)
accuracy_value = accuracy_score(y_test, predictions)

print(f"Test accuracy: {accuracy_value:.3f}")
print(f"Feature index selected at the root node: {decision_tree.tree_.feature[0]}")
# Output: Test accuracy: 0.660
# Output: Feature index selected at the root node: 2
