# File: 04_class_weight.py
# Goal: Compare the unweighted model, class weighting, and SMOTENC on the same test set.
# Weighting treats minority-class errors as more costly; it creates no new rows.
# Baseline: the PR-AUC of random ranking equals the positive rate of the test set.

from pathlib import Path

import pandas as pd
from imblearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, precision_score, recall_score, roc_auc_score
)
from sklearn.model_selection import train_test_split

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from imblearn.over_sampling import SMOTENC

numeric = ["tenure", "MonthlyCharges", "TotalCharges"]
categories = ["Contract", "InternetService", "TechnicalSupport"]

def build_pipeline(method):
    scale = ColumnTransformer([("numeric", StandardScaler(), numeric)], remainder="passthrough")
    encode = ColumnTransformer([
        ("numeric", "passthrough", [0, 1, 2]),
        ("category", OneHotEncoder(drop="first", handle_unknown="ignore"), [3, 4, 5])
    ])
    sampler = SMOTENC(categorical_features=[3, 4, 5], random_state=42)
    weight = "balanced" if method == "weighted" else None
    return Pipeline([
        ("scale", scale),
        ("sample", sampler if method == "smotenc" else "passthrough"),
        ("encode", encode),
        ("model", LogisticRegression(class_weight=weight, max_iter=1000, random_state=42))
    ])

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
features = data_frame[numeric + categories]

training_features, test_features, training_labels, test_labels = train_test_split(
    features, target, test_size=0.30, stratify=target, random_state=42
)

models_by_name = {
    "Unweighted": build_pipeline("plain"),
    "class_weight": build_pipeline("weighted"),
    "SMOTENC": build_pipeline("smotenc"),
}

print(f"{'Approach':<15}{'PR-AUC':>8}{'ROC-AUC':>9}{'Recall':>12}"
      f"{'Precision':>10}{'Flagged':>13}")
for name, model in models_by_name.items():
    model.fit(training_features, training_labels)
    probabilities = model.predict_proba(test_features)[:, 1]
    predictions = model.predict(test_features)  # default threshold 0.5
    print(f"{name:<15}"
          f"{average_precision_score(test_labels, probabilities):>8.3f}"
          f"{roc_auc_score(test_labels, probabilities):>9.3f}"
          f"{recall_score(test_labels, predictions):>12.3f}"
          f"{precision_score(test_labels, predictions, zero_division=0):>10.3f}"
          f"{int(predictions.sum()):>13d}")
print(f"Random-ranking PR-AUC baseline: {test_labels.mean():.3f}")
