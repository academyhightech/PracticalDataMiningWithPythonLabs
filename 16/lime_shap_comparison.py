from pathlib import Path

import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = ["Contract", "InternetService", "TechnicalSupport"]
FEATURES = NUMERIC + CATEGORICAL

def find_dataset(file_name: str, max_depth_to_search: int = 6) -> Path:
    folder = Path.cwd()
    for _ in range(max_depth_to_search):
        candidate_path = folder / "datasets" / file_name
        if candidate_path.exists():
            return candidate_path
        folder = folder.parent
    raise FileNotFoundError(f"'{file_name}' was not found under datasets/.")

data_frame = pd.read_csv(find_dataset("telco_churn_synthetic.csv"))
target = (data_frame["Churn"] == "Yes").astype(int)
x_train, x_test, y_train, y_test = train_test_split(
    data_frame[FEATURES], target, test_size=0.25, stratify=target, random_state=42
)
preprocessing = ColumnTransformer([
    ("numeric_data", StandardScaler(), NUMERIC),
    ("categorical_data", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
], verbose_feature_names_out=False)
model = Pipeline([("preprocessing", preprocessing),
                  ("model", LogisticRegression(max_iter=1000))])
model.fit(x_train, y_train)
customer = x_test.iloc[[int(np.argmax(model.predict_proba(x_test)[:, 1]))]]
print(customer.to_string(index=False))

# SHAP: log-odds contributions; one-hot columns are summed back to their original feature.
z_train = model["preprocessing"].transform(x_train)
background = shap.maskers.Independent(z_train, max_samples=len(z_train))
explanation = shap.LinearExplainer(model["model"], background)(
    model["preprocessing"].transform(customer))
original_names = [name.split("_")[0]
                  for name in model["preprocessing"].get_feature_names_out()]
shap_summary = pd.Series(explanation.values[0]).groupby(original_names).sum()
log_odds = model.decision_function(customer)[0]
print(f"f(x) = {log_odds:.3f} log-odds, probability = {1 / (1 + np.exp(-log_odds)):.3f}")
print(f"φ₀ = {explanation.base_values[0]:.3f}, φ₀ + Σφ = "
      f"{explanation.base_values[0] + shap_summary.sum():.3f}")
for name, value in shap_summary.sort_values(key=abs, ascending=False).items():
    print(f"  SHAP {name:<16} {value:+.3f}")

# LIME sees the categories as integer codes; they are converted back to text before prediction.
codes = {s: sorted(x_train[s].unique()) for s in CATEGORICAL}

def to_codes(df: pd.DataFrame) -> np.ndarray:
    df = df.copy()
    for s in CATEGORICAL:
        df[s] = df[s].map({k: i for i, k in enumerate(codes[s])})
    return df.to_numpy(dtype=float)

def predict_from_codes(array: np.ndarray) -> np.ndarray:
    df = pd.DataFrame(array, columns=FEATURES)
    for s in CATEGORICAL:
        df[s] = [codes[s][int(i)] for i in df[s]]
    return model.predict_proba(df)

category_indices = [FEATURES.index(s) for s in CATEGORICAL]
category_names = dict(zip(category_indices, codes.values()))
for seed in (42, 7):
    lime_explainer = LimeTabularExplainer(
        to_codes(x_train), feature_names=FEATURES,
        categorical_features=category_indices, categorical_names=category_names,
        random_state=seed,
    )
    result = lime_explainer.explain_instance(
        to_codes(customer)[0], predict_from_codes, num_features=3)
    for condition, weight in result.as_list():
        print(f"  LIME (seed {seed:>2}) {condition:<26} {weight:+.3f}")
