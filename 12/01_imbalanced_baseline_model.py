# File: 01_imbalanced_baseline_model.py
# Purpose: To show that high accuracy can hide the minority class.
# The dataset is synthetic; it is a deliberately intensified variant to show
# the effect of imbalance (the ratio in the main Telco data is ~26.5%).
# Outputs should be interpreted with respect to the churn class.

from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

def find_dataset(file_name: str, max_depth_to_search: int = 6) -> Path:
    current_dir = Path.cwd()
    for _ in range(max_depth_to_search):
        candidate_path = current_dir / "datasets" / file_name
        if candidate_path.exists():
            return candidate_path
        current_dir = current_dir.parent
    raise FileNotFoundError(f"'{file_name}' not found under datasets/.")

data_frame = pd.read_csv(find_dataset("telco_churn_synthetic_severe.csv"))
target = (data_frame["Churn"] == "Yes").astype(int)
numeric_data = data_frame[["tenure", "MonthlyCharges", "TotalCharges"]]
categorical_data = pd.get_dummies(
    data_frame[["Contract", "InternetService", "TechnicalSupport"]], drop_first=True
)
features = pd.concat([numeric_data, categorical_data], axis=1)

training_features, test_features, training_labels, test_labels = train_test_split(
    features, target, test_size=0.30, stratify=target, random_state=42
)

baseline_model = LogisticRegression(max_iter=1000, random_state=42)
baseline_model.fit(training_features, training_labels)
predicted_labels = baseline_model.predict(test_features)

print("Confusion matrix:")
print(confusion_matrix(test_labels, predicted_labels))
# zero_division=0: if there are no positive predictions, precision is printed as 0 (0/0 is undefined).
print(classification_report(test_labels, predicted_labels, digits=3, zero_division=0))
