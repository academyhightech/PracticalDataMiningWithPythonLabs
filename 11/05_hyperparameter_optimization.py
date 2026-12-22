# File: 05_hyperparameter_optimization.py
import time
import optuna
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from xgboost import XGBClassifier

optuna.logging.set_verbosity(optuna.logging.WARNING)

feature_matrix, target_label = make_classification(
    n_samples=800, n_features=15, n_informative=8, random_state=42
)
trainX, testX, trainY, testY = train_test_split(
    feature_matrix, target_label, test_size=0.2, random_state=42
)

# --- GridSearchCV: even a small grid means 2x2x2 = 8 combinations ---
paramGrid = {
    "max_depth": [3, 5],
    "learning_rate": [0.05, 0.1],
    "n_estimators": [100, 150],
}
gridStart = time.time()
gridSearch = GridSearchCV(
    XGBClassifier(eval_metric="logloss", random_state=42),
    paramGrid, scoring="roc_auc", cv=3, n_jobs=1,
)
gridSearch.fit(trainX, trainY)
gridDuration = time.time() - gridStart
print(f"GridSearch: best AUC={gridSearch.best_score_:.4f}, time={gridDuration:.1f} s")

# --- Optuna: a search that chooses the next trial based on previous ones ---
def objective(trial):
    params = {
        "max_depth": trial.suggest_int("max_depth", 3, 5),
        "learning_rate": trial.suggest_float("learning_rate", 0.05, 0.1, log=True),
        "n_estimators": trial.suggest_int("n_estimators", 100, 150),
    }
    model = XGBClassifier(eval_metric="logloss", random_state=42, **params)
    return cross_val_score(model, trainX, trainY, scoring="roc_auc", cv=3).mean()

# By default, TPE picks the first 10 trials at random; with an 8-trial budget,
# TPE would never kick in. So the random startup is reduced to 3 trials.
sampler = optuna.samplers.TPESampler(seed=42, n_startup_trials=3)
optunaStart = time.time()
study = optuna.create_study(direction="maximize", sampler=sampler)
study.optimize(objective, n_trials=8)
optunaDuration = time.time() - optunaStart
print(f"Optuna: best AUC={study.best_value:.4f}, time={optunaDuration:.1f} s")
print(f"GridSearch parameters: {gridSearch.best_params_}")
optunaParams = {
    name: round(value, 4) for name, value in study.best_params.items()
}
print(f"Optuna parameters: {optunaParams}")
