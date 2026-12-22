# File: 03_imblearn_pipeline_prauc.py
# Goal: Run scaling, SMOTE, and the model inside a leakage-free Pipeline.
# Cross-validation applies SMOTENC only to the training part of each fold.
# The fold scores show how much a single split can fluctuate.

from pathlib import Path

import pandas as pd
from imblearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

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


from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    features, target, test_size=0.30, stratify=target, random_state=42
)
validation_pipeline = build_pipeline("smotenc")
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
ap_scores = cross_val_score(
    validation_pipeline, X_train, y_train,
    scoring="average_precision", cv=folds
)

print("Fold PR-AUC:", ap_scores.round(3))
print(f"Mean PR-AUC: {ap_scores.mean():.3f}")
print(f"Standard deviation: {ap_scores.std():.3f}")
