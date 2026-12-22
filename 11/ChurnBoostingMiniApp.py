# File: ChurnBoostingMiniApp.py
import time
import optuna
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import roc_auc_score, f1_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

optuna.logging.set_verbosity(optuna.logging.WARNING)

class ChurnBoostingPipeline:
    """End-to-end boosting comparison pipeline for Elif's churn project."""

    def __init__(self, feature_matrix, target_label, random_state=42):
        self.trainX, self.testX, self.trainY, self.testY = train_test_split(
            feature_matrix, target_label, test_size=0.2,
            stratify=target_label, random_state=random_state,
        )
        self.random_state = random_state
        self.bestParams = None
        self.bestModel = None

    def compareBaselineModels(self):
        # Compares XGBoost and LightGBM with near-default parameters
        modelsByName = {
            "XGBoost": XGBClassifier(
                n_estimators=200, max_depth=4, learning_rate=0.1,
                eval_metric="logloss", random_state=self.random_state,
            ),
            "LightGBM": LGBMClassifier(
                n_estimators=200, max_depth=4, learning_rate=0.1,
                random_state=self.random_state, verbose=-1,
            ),
        }
        results = {}
        for name, model in modelsByName.items():
            start = time.time()
            model.fit(self.trainX, self.trainY)
            elapsed = time.time() - start
            probabilities = model.predict_proba(self.testX)[:, 1]
            results[name] = {
                "auc": roc_auc_score(self.testY, probabilities),
                "f1": f1_score(self.testY, model.predict(self.testX)),
                "elapsed": round(elapsed, 3),
            }
        return results

    def _objective(self, trial):
        # Optuna trial function: searches the XGBoost hyperparameter space
        params = {
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 100, 300),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        }
        model = XGBClassifier(
            eval_metric="logloss", random_state=self.random_state,
            n_jobs=1, **params,  # one thread keeps subsample reproducible
        )
        return cross_val_score(
            model, self.trainX, self.trainY, scoring="roc_auc", cv=3
        ).mean()

    def optimizeWithOptuna(self, n_trials=20):
        # Seeded sampler: the same trials on every run with the same data
        sampler = optuna.samplers.TPESampler(seed=self.random_state)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        study.optimize(self._objective, n_trials=n_trials)
        self.bestParams = study.best_params
        return study.best_params, study.best_value

    def trainBestModel(self):
        if self.bestParams is None:
            raise RuntimeError("optimizeWithOptuna() must be called first")
        self.bestModel = XGBClassifier(
            eval_metric="logloss", random_state=self.random_state,
            n_jobs=1, **self.bestParams,
        )
        self.bestModel.fit(self.trainX, self.trainY)
        probabilities = self.bestModel.predict_proba(self.testX)[:, 1]
        return roc_auc_score(self.testY, probabilities)

def main():
    # Synthetic data resembling Elif's churn scenario, close to class imbalance
    feature_matrix, target_label = make_classification(
        n_samples=3000, n_features=15, n_informative=8,
        weights=[0.75, 0.25], random_state=42,
    )

    pipeline = ChurnBoostingPipeline(feature_matrix, target_label)

    print("--- Baseline model comparison ---")
    baselineResults = pipeline.compareBaselineModels()
    for name, metrics in baselineResults.items():
        print(f"{name}: AUC={metrics['auc']:.4f}, F1={metrics['f1']:.4f}, "
              f"time={metrics['elapsed']} s")

    print("\n--- Optuna optimization ---")
    bestParams, bestCvScore = pipeline.optimizeWithOptuna(n_trials=20)
    print(f"Best CV AUC: {bestCvScore:.4f}")
    roundedParams = {
        name: round(value, 4) for name, value in bestParams.items()
    }
    print("Best parameters:")
    print(f"  {roundedParams}")

    testAuc = pipeline.trainBestModel()
    print(f"\nTest AUC of the optimized model: {testAuc:.4f}")

if __name__ == "__main__":
    main()
