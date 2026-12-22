# File: 07_smotenc_categorical.py
# Purpose: show that SMOTE creates invalid customers on one-hot columns and compare it
# with SMOTENC. For categorical columns, SMOTENC takes the majority value of the neighbors.

from pathlib import Path

import pandas as pd
from imblearn.over_sampling import SMOTE, SMOTENC
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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
numeric_names = ["tenure", "MonthlyCharges", "TotalCharges"]
categorical_names = ["Contract", "InternetService", "TechnicalSupport"]

# 1) As in the chapter's code: plain SMOTE on the one-hot columns.
features = pd.concat(
    [data_frame[numeric_names], pd.get_dummies(data_frame[categorical_names], drop_first=True)], axis=1
)
train_x, test_x, train_y, test_y = train_test_split(
    features, target, test_size=0.30, stratify=target, random_state=42
)
balanced_x, _ = SMOTE(random_state=42).fit_resample(train_x, train_y)
synthetic = balanced_x.iloc[len(train_x):]
two_contracts = synthetic["Contract_One year"] & synthetic["Contract_Two year"]
two_internet = synthetic["InternetService_Fiber optic"] & synthetic["InternetService_No"]
invalid = int((two_contracts | two_internet).sum())
print(f"SMOTE: {invalid} / {len(synthetic)} synthetic rows carry impossible categories")

# 2) SMOTENC: categorical columns stay raw; encoding happens after resampling.
raw_x = data_frame[numeric_names + categorical_names]
train_x, test_x, train_y, test_y = train_test_split(
    raw_x, target, test_size=0.30, stratify=target, random_state=42
)
scale = ColumnTransformer(
    [("numeric_data", StandardScaler(), numeric_names)],
    remainder="passthrough", verbose_feature_names_out=False,
).set_output(transform="pandas")
encode = ColumnTransformer(
    [("categorical_data", OneHotEncoder(drop="first"), categorical_names)], remainder="passthrough"
)
smotenc_pipeline = Pipeline(steps=[
    ("scaling", scale),
    ("smotenc", SMOTENC(categorical_features=categorical_names, random_state=42)),
    ("encoding", encode),
    ("model", LogisticRegression(max_iter=1000, random_state=42)),
])
smotenc_pipeline.fit(train_x, train_y)
score = average_precision_score(test_y, smotenc_pipeline.predict_proba(test_x)[:, 1])
print(f"SMOTENC Pipeline PR-AUC: {score:.3f}")
