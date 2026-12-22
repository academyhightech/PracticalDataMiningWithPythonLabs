from pathlib import Path

import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

def find_dataset(file_name: str, max_depth_to_search: int = 6) -> Path:
    folder = Path.cwd()
    for _ in range(max_depth_to_search):
        candidate_path = folder / "datasets" / file_name
        if candidate_path.exists():
            return candidate_path
        folder = folder.parent
    raise FileNotFoundError(f"'{file_name}' was not found under datasets/.")

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = ["Contract", "InternetService", "TechnicalSupport"]

# Preprocessing and the model live in a single Pipeline; both are refit in every fold.
# If SMOTE is requested, it is added as a step that runs only on the training folds.
def build_pipeline(model, smote: bool = False) -> Pipeline:
    preprocessing = ColumnTransformer([
        ("numeric_data", StandardScaler(), NUMERIC),
        ("categorical_data", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    steps = [("preprocessing", preprocessing)]
    if smote:
        steps.append(("smote", SMOTE(random_state=42)))
    steps.append(("model", model))
    return Pipeline(steps)

data_frame = pd.read_csv(find_dataset("telco_churn_synthetic.csv"))
target = (data_frame["Churn"] == "Yes").astype(int)
x_train, x_test, y_train, y_test = train_test_split(
    data_frame[NUMERIC + CATEGORICAL], target, test_size=0.25, stratify=target,
    random_state=42,
)
# The test set is held out here and is not used until the final evaluation.
n_negative, n_positive = (y_train == 0).sum(), (y_train == 1).sum()
weight = n_negative / n_positive
print(f"Training: {len(x_train)} customers ({n_positive} churned), test: {len(x_test)}")
print(f"scale_pos_weight = {n_negative} / {n_positive} = {weight:.2f}")

xgb_params = dict(n_estimators=200, max_depth=3, learning_rate=0.05,
                  eval_metric="logloss", random_state=42, n_jobs=1)
candidates = {
    "Logistic regression": build_pipeline(LogisticRegression(max_iter=1000)),
    "XGBoost": build_pipeline(XGBClassifier(**xgb_params)),
    "XGBoost + scale_pos_weight": build_pipeline(
        XGBClassifier(scale_pos_weight=weight, **xgb_params)),
    "XGBoost + SMOTE": build_pipeline(XGBClassifier(**xgb_params), smote=True),
}
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for name, pipeline in candidates.items():
    scores = cross_val_score(pipeline, x_train, y_train, cv=folds,
                             scoring="average_precision")
    print(f"{name:<27} PR-AUC (5 folds): {scores.mean():.3f} ± {scores.std():.3f}")
