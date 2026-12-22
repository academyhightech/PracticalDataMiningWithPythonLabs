from pathlib import Path

import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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

# SHAP values are summed per original column (one-hot columns are merged).
# The mean of the absolute values across test customers is written to the report.
def write_executive_report(effects: pd.Series, report_path: Path) -> None:
    lines = ["# Telco Churn XAI Report", "", "## Most influential factors (test set)"]
    for feature, effect in effects.items():
        lines.append(f"- {feature}: mean |SHAP| {effect:.3f} (log-odds)")
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report created: {report_path}")

data_frame = pd.read_csv(find_dataset("telco_churn_synthetic.csv"))
target = (data_frame["Churn"] == "Yes").astype(int)
x_train, x_test, y_train, y_test = train_test_split(
    data_frame[NUMERIC + CATEGORICAL], target, test_size=0.25, stratify=target,
    random_state=42,
)
preprocessing = ColumnTransformer([
    ("numeric_data", StandardScaler(), NUMERIC),
    ("categorical_data", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
], verbose_feature_names_out=False)
model = Pipeline([("preprocessing", preprocessing),
                  ("model", LogisticRegression(max_iter=1000))])
model.fit(x_train, y_train)  # The model sees only the training set.

# The background is the training set; the explained rows are test customers.
z_train = model["preprocessing"].transform(x_train)
z_test = model["preprocessing"].transform(x_test)
background = shap.maskers.Independent(z_train, max_samples=len(z_train))
explainer_model = shap.LinearExplainer(model["model"], background)
shap_values = explainer_model(z_test).values

column_names = model["preprocessing"].get_feature_names_out()
original_names = [name.split("_")[0] for name in column_names]
column_shap = pd.DataFrame(shap_values.T, index=column_names)
original_shap = column_shap.groupby(original_names).sum()  # row: feature, column: customer
effects = original_shap.abs().mean(axis=1).sort_values(ascending=False)

report_path = Path("xai_report.md")
write_executive_report(effects, report_path)
print(report_path.read_text(encoding="utf-8"))
