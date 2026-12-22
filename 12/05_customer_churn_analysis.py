# File: 05_customer_churn_analysis.py
# Purpose: Combine data validation, a leakage-free Pipeline, and metric reporting.
# The strategy is selected based on the minority observation count.

from pathlib import Path

import pandas as pd
from imblearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report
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
    raise FileNotFoundError(f"'{file_name}' not found under datasets/.")

class ChurnAnalysis:
    def load_data(self):
        data_frame = pd.read_csv(find_dataset("telco_churn_synthetic_severe.csv"))
        target = (data_frame["Churn"] == "Yes").astype(int)
        features = data_frame[numeric + categories]

        return features, target

    def choose_model(self, minority_count):
        if minority_count >= 20:
            return build_pipeline("smotenc"), "SMOTENC Pipeline"
        return build_pipeline("weighted"), "Class-weight Pipeline"

    def run_analysis(self):
        features, target = self.load_data()
        if len(features) != len(target):
            raise ValueError("Feature and target row counts must be equal.")

        train_x, test_x, train_y, test_y = train_test_split(
            features, target, test_size=0.30,
            stratify=target, random_state=42
        )
        minority_count = int(train_y.sum())
        pipeline, approach = self.choose_model(minority_count)
        pipeline.fit(train_x, train_y)

        probabilities = pipeline.predict_proba(test_x)[:, 1]
        predicted_labels = pipeline.predict(test_x)
        pr_auc = average_precision_score(test_y, probabilities)

        print(f"Selected approach: {approach}")
        print(f"Training minority count: {minority_count}")
        print(f"Test PR-AUC: {pr_auc:.3f}")
        print(classification_report(test_y, predicted_labels, digits=3))

if __name__ == "__main__":
    ChurnAnalysis().run_analysis()
