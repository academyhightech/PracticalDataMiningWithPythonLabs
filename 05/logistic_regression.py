import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Data and split from the decision tree setup code (same seeds)
np.random.seed(42)
sample_count = 200
contract_months = np.random.randint(1, 60, sample_count)
monthly_bill = np.random.uniform(20, 150, sample_count)
complaint_count = np.random.randint(0, 6, sample_count)
churn_label = (
    (contract_months < 12).astype(int) * 0.5
    + (complaint_count >= 3).astype(int) * 0.5
    + np.random.normal(0, 0.15, sample_count)
) > 0.5
churn_label = churn_label.astype(int)
feature_matrix = np.column_stack([contract_months, monthly_bill, complaint_count])
X_train, X_test, y_train, y_test = train_test_split(
    feature_matrix, churn_label, test_size=0.25, random_state=42
)

# Scaling and model in a single Pipeline: the scaler sees only the training data
logistic_model = Pipeline([
    ("scaler", StandardScaler()),
    ("logistic", LogisticRegression(random_state=42)),
])
logistic_model.fit(X_train, y_train)
accuracy_value = accuracy_score(y_test, logistic_model.predict(X_test))
print(f"Test accuracy: {accuracy_value:.3f}")

# Coefficients are for standardized features: a one-standard-deviation increase
logistic = logistic_model.named_steps["logistic"]
print(f"Intercept β0 = {logistic.intercept_[0]:+.3f}")
feature_names = ["contract_months", "monthly_bill", "complaint_count"]
for name, beta in zip(feature_names, logistic.coef_[0]):
    print(f"{name:16s} β = {beta:+.3f}   exp(β) = {np.exp(beta):.3f}")

# Two new customers: z = β0 + Σ βj·xj, probability = sigmoid(z)
new_customers = np.array([[6, 90.0, 4], [40, 90.0, 0]])
z_values = logistic_model.decision_function(new_customers)
sigmoid = 1 / (1 + np.exp(-z_values))
probabilities = logistic_model.predict_proba(new_customers)[:, 1]
for z, s, p in zip(z_values, sigmoid, probabilities):
    print(f"z = {z:+.3f}  sigmoid(z) = {s:.3f}  predict_proba = {p:.3f}")
