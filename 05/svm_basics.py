import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# Data and split from the k-NN code (same seeds)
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

# Scaling and SVM in one Pipeline; we compare the two kernels with the same C
for kernel in ["linear", "rbf"]:
    svm_model = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel=kernel, C=1.0, random_state=42)),
    ])
    svm_model.fit(X_train, y_train)
    accuracy = accuracy_score(y_test, svm_model.predict(X_test))
    svm = svm_model.named_steps["svm"]
    print(
        f"{kernel:6s} | test accuracy: {accuracy:.3f} | "
        f"support vectors: {svm.n_support_.sum()} / {len(X_train)} "
        f"(per class {svm.n_support_.tolist()})"
    )

# When the scales differ greatly: total bill (months x TL) is a column in the thousands of units
total_bill = contract_months * monthly_bill
wide_matrix = np.column_stack([contract_months, monthly_bill, total_bill])
W_train, W_test, wy_train, wy_test = train_test_split(
    wide_matrix, churn_label, test_size=0.3, random_state=11
)
raw_model = SVC(kernel="rbf", random_state=42).fit(W_train, wy_train)
scaled_model = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(kernel="rbf", random_state=42)),
]).fit(W_train, wy_train)
print(f"3 features, unscaled : {accuracy_score(wy_test, raw_model.predict(W_test)):.3f}")
print(f"3 features, scaled   : {accuracy_score(wy_test, scaled_model.predict(W_test)):.3f}")

# Raw SVM output: signed score (from the last model in the loop, i.e., RBF)
new_customers = np.array([[6, 90.0], [40, 90.0]])
decision_scores = svm_model.decision_function(new_customers)
predicted_labels = svm_model.predict(new_customers)
for customer, score, prediction in zip(new_customers, decision_scores, predicted_labels):
    print(
        f"contract={customer[0]:.0f} months, bill={customer[1]:.0f} TL -> "
        f"score = {score:+.3f}, prediction = {prediction}"
    )
# Output: linear | test accuracy: 0.867 | support vectors: 82 / 175 (per class [41, 41])
# Output: rbf    | test accuracy: 0.947 | support vectors: 52 / 175 (per class [26, 26])
# Output: 3 features, unscaled : 0.747
# Output: 3 features, scaled   : 0.947
# Output: contract=6 months, bill=90 TL -> score = +1.481, prediction = 1
# Output: contract=40 months, bill=90 TL -> score = -1.468, prediction = 0
