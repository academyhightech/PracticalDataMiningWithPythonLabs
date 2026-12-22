from pathlib import Path

import optuna
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

optuna.logging.set_verbosity(optuna.logging.WARNING)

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
FOLDS = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def build_pipeline(model) -> Pipeline:
    preprocessing = ColumnTransformer([
        ("numeric_data", StandardScaler(), NUMERIC),
        ("categorical_data", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("preprocessing", preprocessing), ("model", model)])

def cv_pr_auc(pipeline, x, y) -> float:
    return cross_val_score(pipeline, x, y, cv=FOLDS,
                           scoring="average_precision").mean()

# One thread keeps the search reproducible across computers.
# Each trial is scored only with 5-fold CV on the training set.
# The test set never enters the search; the chosen model sees it only once.
def objective(trial, x_train, y_train) -> float:
    model = XGBClassifier(
        n_estimators=trial.suggest_int("n_estimators", 50, 400),
        max_depth=trial.suggest_int("max_depth", 2, 6),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        subsample=trial.suggest_float("subsample", 0.6, 1.0),
        min_child_weight=trial.suggest_int("min_child_weight", 1, 20),
        eval_metric="logloss", random_state=42, n_jobs=1,
    )
    return cv_pr_auc(build_pipeline(model), x_train, y_train)

data_frame = pd.read_csv(find_dataset("telco_churn_synthetic.csv"))
target = (data_frame["Churn"] == "Yes").astype(int)
x_train, x_test, y_train, y_test = train_test_split(
    data_frame[NUMERIC + CATEGORICAL], target, test_size=0.25, stratify=target,
    random_state=42,
)

sampler = optuna.samplers.TPESampler(seed=42, n_startup_trials=3)
study = optuna.create_study(direction="maximize", sampler=sampler)
study.optimize(lambda d: objective(d, x_train, y_train), n_trials=20)
print(f"Best XGBoost CV PR-AUC: {study.best_value:.3f}")
for name, value in study.best_params.items():
    print(f"  {name} = {round(value, 3)}")

baseline = build_pipeline(LogisticRegression(max_iter=1000))
baseline_score = cv_pr_auc(baseline, x_train, y_train)
print(f"Logistic regression CV PR-AUC: {baseline_score:.3f}")

# Selection is made by CV score; the winner is refit on the full training set.
if study.best_value > baseline_score:
    selected_name = "XGBoost"
    selected = build_pipeline(XGBClassifier(
        **study.best_params, eval_metric="logloss", random_state=42, n_jobs=1))
else:
    selected_name, selected = "Logistic regression", baseline
selected.fit(x_train, y_train)
test_score = average_precision_score(y_test, selected.predict_proba(x_test)[:, 1])
print(f"Selected model: {selected_name}, test PR-AUC (single measurement): {test_score:.3f}")
