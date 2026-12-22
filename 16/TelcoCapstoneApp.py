from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = ["Contract", "InternetService", "TechnicalSupport"]
CAMPAIGN_COST, RETENTION_VALUE = 35.0, 180.0

def find_dataset(file_name: str, max_depth_to_search: int = 6) -> Path:
    folder = Path.cwd()
    for _ in range(max_depth_to_search):
        candidate_path = folder / "datasets" / file_name
        if candidate_path.exists():
            return candidate_path
        folder = folder.parent
    raise FileNotFoundError(f"'{file_name}' was not found under datasets/.")

# The synthetic Telco Churn data is read from the supplied file
# datasets/telco_churn_synthetic.csv.
def prepare_data() -> tuple[pd.DataFrame, pd.Series]:
    data_frame = pd.read_csv(find_dataset("telco_churn_synthetic.csv"))
    target = (data_frame["Churn"] == "Yes").astype(int).rename("Churn")
    return data_frame[NUMERIC + CATEGORICAL], target

def build_model() -> Pipeline:
    preprocessing = ColumnTransformer([
        ("numeric_data", StandardScaler(), NUMERIC),
        ("categorical_data", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("preprocessing", preprocessing),
                     ("model", LogisticRegression(max_iter=1000))])

def net_value(y, probabilities, threshold: float) -> float:
    selected = probabilities >= threshold
    true_positives = (selected & (y.to_numpy() == 1)).sum()
    return true_positives * RETENTION_VALUE - selected.sum() * CAMPAIGN_COST

# The threshold is chosen from the out-of-fold (OOF) probabilities of the training set.
def choose_threshold(model, x_train, y_train) -> float:
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = cross_val_predict(model, x_train, y_train, cv=folds,
                            method="predict_proba")[:, 1]
    candidates = np.round(np.arange(0.10, 0.71, 0.05), 2)
    values = [net_value(y_train, oof, e) for e in candidates]
    return float(candidates[int(np.argmax(values))])

def build_executive_summary(y_test, probabilities, threshold: float) -> str:
    selected = probabilities >= threshold
    return (
        "# Executive Summary\n\n"
        f"- Test PR-AUC: {average_precision_score(y_test, probabilities):.3f}\n"
        f"- Decision threshold (selected with training OOF): {threshold:.2f}\n"
        f"- Priority customers: {selected.sum()} / {len(y_test)}, "
        f"actual churners: {(selected & (y_test.to_numpy() == 1)).sum()}\n"
        f"- Net value if all contacted churners stay: "
        f"{net_value(y_test, probabilities, threshold):.0f} TL\n"
        "- Recommendation: A human-approved offer process should be "
        "started for at-risk customers.\n"
    )

def main() -> None:
    features, target = prepare_data()
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.25, stratify=target, random_state=42
    )
    model = build_model()
    threshold = choose_threshold(model, x_train, y_train)
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_test)[:, 1]  # Test set is used only here.
    report = build_executive_summary(y_test, probabilities, threshold)
    Path("executive_summary.md").write_text(report, encoding="utf-8")
    print(f"Training: {len(x_train)}, test: {len(x_test)} customers")
    print(report)

if __name__ == "__main__":
    main()
