from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = ["Contract", "InternetService", "TechnicalSupport"]
THRESHOLD = 0.20  # threshold chosen from TelcoCapstoneApp.py's training OOF probabilities

def find_dataset(file_name: str, max_depth_to_search: int = 6) -> Path:
    folder = Path.cwd()
    for _ in range(max_depth_to_search):
        candidate_path = folder / "datasets" / file_name
        if candidate_path.exists():
            return candidate_path
        folder = folder.parent
    raise FileNotFoundError(f"'{file_name}' not found under datasets/.")

def psi(expected, observed, bins: int = 10, eps: float = 1e-4) -> float:
    # Boundaries are the deciles of the training distribution; the endpoints are opened to infinity.
    boundaries = np.quantile(expected, np.linspace(0, 1, bins + 1))
    boundaries[0], boundaries[-1] = -np.inf, np.inf
    p = np.histogram(expected, boundaries)[0] / len(expected)
    q = np.histogram(observed, boundaries)[0] / len(observed)
    q = np.where(q > 0, q, eps)  # empty bin: use ε instead of q (Chapter 15 rule)
    return float(np.sum((q - p) * np.log(q / p)))

data_frame = pd.read_csv(find_dataset("telco_churn_synthetic.csv"))
target = (data_frame["Churn"] == "Yes").astype(int)
x_train, x_test, y_train, y_test = train_test_split(
    data_frame[NUMERIC + CATEGORICAL], target, test_size=0.25, stratify=target,
    random_state=42,
)
preprocessing = ColumnTransformer([
    ("numeric_data", StandardScaler(), NUMERIC),
    ("categorical_data", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
])
model = Pipeline([("preprocessing", preprocessing),
                  ("model", LogisticRegression(max_iter=1000))])
model.fit(x_train, y_train)

# 1) Fairness: the data has no protected attribute; contract type is the proxy variable.
decision = model.predict_proba(x_test)[:, 1] >= THRESHOLD
group = np.where(x_test["Contract"] == "Month-to-month", "Monthly", "Committed")
table = pd.DataFrame({"group": group, "decision": decision, "actual": y_test.to_numpy()})
churners = table[table["actual"] == 1]
summary = pd.DataFrame({
    "n": table.groupby("group").size(),
    "positive_decision_rate": table.groupby("group")["decision"].mean(),
    "true_positive_rate": churners.groupby("group")["decision"].mean(),
})
print(summary.round(3))
difference = summary.max() - summary.min()
print(f"Δ_DP = {difference['positive_decision_rate']:.3f}, "
      f"Δ_EO = {difference['true_positive_rate']:.3f}")

# 2) Drift: simulate next month's batch with a 15% price increase.
new_batch = x_test.copy()
new_batch["MonthlyCharges"] = new_batch["MonthlyCharges"] * 1.15
training_scores = model.predict_proba(x_train)[:, 1]
new_scores = model.predict_proba(new_batch)[:, 1]
measurements = {
    "tenure": psi(x_train["tenure"], new_batch["tenure"]),
    "MonthlyCharges": psi(x_train["MonthlyCharges"], new_batch["MonthlyCharges"]),
    "churn score": psi(training_scores, new_scores),
}
for name, value in measurements.items():
    status = "stable" if value < 0.1 else "watch" if value <= 0.25 else "intervene"
    print(f"PSI {name:<15} {value:.3f}  {status}")
