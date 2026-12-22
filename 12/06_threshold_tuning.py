# File: 06_threshold_tuning.py
# Purpose: Choose the decision threshold from the training folds without looking at the test set.
# Goal: the highest threshold that catches at least 70% of churners.
# The selected threshold is applied to the test set only once.

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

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
train_x, test_x, train_y, test_y = train_test_split(
    features, target, test_size=0.30, stratify=target, random_state=42
)

# Unweighted model; no rebalancing, only the threshold will be tuned.
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
out_of_fold = cross_val_predict(
    model, train_x, train_y, cv=folds, method="predict_proba"
)[:, 1]

print("Threshold  Flagged  Recall  Precision  (train, out-of-fold)")
for threshold in [0.50, 0.20, 0.10, 0.06, 0.05]:
    predictions = (out_of_fold >= threshold).astype(int)
    print(f"{threshold:.2f}  {predictions.sum():>11d}  {recall_score(train_y, predictions):>10.3f}"
          f"  {precision_score(train_y, predictions, zero_division=0):>8.3f}")

candidates = np.arange(0.01, 0.51, 0.01)
eligible = [e for e in candidates if recall_score(train_y, out_of_fold >= e) >= 0.70]
selected = max(eligible)

model.fit(train_x, train_y)
test_predictions = (model.predict_proba(test_x)[:, 1] >= selected).astype(int)
print(f"Selected threshold: {selected:.2f}")
print(f"Test: {test_predictions.sum()} customers flagged, "
      f"{int(test_predictions[test_y.to_numpy() == 1].sum())} / {int(test_y.sum())} churners "
      f"caught")
print(f"Test recall: {recall_score(test_y, test_predictions):.3f}, "
      f"precision: {precision_score(test_y, test_predictions):.3f}")
