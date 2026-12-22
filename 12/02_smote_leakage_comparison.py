# File: 02_smote_leakage_comparison.py
# Purpose: Compare the incorrect and correct SMOTE ordering.
# SMOTE should run only inside the training set.
# The leaky path's test set is full of synthetic rows; its positive rate is also printed.

from pathlib import Path

import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score
from sklearn.linear_model import LogisticRegression

def find_dataset(file_name: str, max_depth_to_search: int = 6) -> Path:
    current_dir = Path.cwd()
    for _ in range(max_depth_to_search):
        candidate_path = current_dir / "datasets" / file_name
        if candidate_path.exists():
            return candidate_path
        current_dir = current_dir.parent
    raise FileNotFoundError(f"'{file_name}' was not found under datasets/.")

data_frame = pd.read_csv(find_dataset("telco_churn_synthetic_severe.csv"))
target = (data_frame["Churn"] == "Yes").astype(int)
numeric_data = data_frame[["tenure", "MonthlyCharges", "TotalCharges"]]
categorical_data = pd.get_dummies(
    data_frame[["Contract", "InternetService", "TechnicalSupport"]], drop_first=True
)
features = pd.concat([numeric_data, categorical_data], axis=1)

# Incorrect order: SMOTE on all the data first, then split.
smote = SMOTE(random_state=42)
leaky_features, leaky_target = smote.fit_resample(features, target)
leaky_train_x, leaky_test_x, leaky_train_y, leaky_test_y = train_test_split(
    leaky_features, leaky_target, test_size=0.30, random_state=42
)
leaky_model = LogisticRegression(max_iter=1000).fit(leaky_train_x, leaky_train_y)
leaky_score = average_precision_score(
    leaky_test_y, leaky_model.predict_proba(leaky_test_x)[:, 1]
)

# Correct order: stratified split first, SMOTE on the training set only.
train_x, test_x, train_y, test_y = train_test_split(
    features, target, test_size=0.30, stratify=target, random_state=42
)
balanced_train_x, balanced_train_y = smote.fit_resample(train_x, train_y)
leak_free_model = LogisticRegression(max_iter=1000).fit(balanced_train_x, balanced_train_y)
leak_free_score = average_precision_score(test_y, leak_free_model.predict_proba(test_x)[:, 1])

# The leaky model's score on the same 600 original customers.
same_test_score = average_precision_score(
    test_y, leaky_model.predict_proba(test_x)[:, 1]
)

print(f"Leaky test: {len(leaky_test_y)} rows, positive rate {leaky_test_y.mean():.3f}")
print(f"Leak-free test: {len(test_y)} rows, positive rate {test_y.mean():.3f}")
print(f"Leaky PR-AUC (on its own test set): {leaky_score:.3f}")
print(f"Leak-free PR-AUC: {leak_free_score:.3f}")
print(f"Leaky model, on the leak-free test: {same_test_score:.3f}")
