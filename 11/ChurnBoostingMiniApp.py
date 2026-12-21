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

    def __init__(self, ozellikMatrisi, hedefEtiket, random_state=42):
        self.egitimX, self.testX, self.egitimY, self.testY = train_test_split(
            ozellikMatrisi, hedefEtiket, test_size=0.2,
            stratify=hedefEtiket, random_state=random_state,
        )
        self.random_state = random_state
        self.enIyiParametreler = None
        self.enIyiModel = None

    def temelModelleriKarsilastir(self):
        # Compares XGBoost and LightGBM with near-default parameters
        modelSozlugu = {
            "XGBoost": XGBClassifier(
                n_estimators=200, max_depth=4, learning_rate=0.1,
                eval_metric="logloss", random_state=self.random_state,
            ),
            "LightGBM": LGBMClassifier(
                n_estimators=200, max_depth=4, learning_rate=0.1,
                random_state=self.random_state, verbose=-1,
            ),
        }
        sonuclar = {}
        for ad, model in modelSozlugu.items():
            baslangic = time.time()
            model.fit(self.egitimX, self.egitimY)
            sure = time.time() - baslangic
            olasilik = model.predict_proba(self.testX)[:, 1]
            sonuclar[ad] = {
                "auc": roc_auc_score(self.testY, olasilik),
                "f1": f1_score(self.testY, model.predict(self.testX)),
                "sure": round(sure, 3),
            }
        return sonuclar

    def _hedefFonksiyon(self, trial):
        # Optuna trial function: searches the XGBoost hyperparameter space
        parametreler = {
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 100, 300),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        }
        model = XGBClassifier(
            eval_metric="logloss", random_state=self.random_state, **parametreler
        )
        return cross_val_score(
            model, self.egitimX, self.egitimY, scoring="roc_auc", cv=3
        ).mean()

    def optunaIleOptimizeEt(self, n_trials=20):
        # Seeded sampler: the same trials on every run with the same data
        ornekleyici = optuna.samplers.TPESampler(seed=self.random_state)
        calisma = optuna.create_study(direction="maximize", sampler=ornekleyici)
        calisma.optimize(self._hedefFonksiyon, n_trials=n_trials)
        self.enIyiParametreler = calisma.best_params
        return calisma.best_params, calisma.best_value

    def enIyiModeliEgit(self):
        if self.enIyiParametreler is None:
            raise RuntimeError("optunaIleOptimizeEt() must be called first")
        self.enIyiModel = XGBClassifier(
            eval_metric="logloss", random_state=self.random_state,
            **self.enIyiParametreler,
        )
        self.enIyiModel.fit(self.egitimX, self.egitimY)
        olasilik = self.enIyiModel.predict_proba(self.testX)[:, 1]
        return roc_auc_score(self.testY, olasilik)

def ana():
    # Synthetic data resembling Elif's churn scenario, close to class imbalance
    ozellikMatrisi, hedefEtiket = make_classification(
        n_samples=3000, n_features=15, n_informative=8,
        weights=[0.75, 0.25], random_state=42,
    )

    hat = ChurnBoostingPipeline(ozellikMatrisi, hedefEtiket)

    print("--- Baseline model comparison ---")
    temelSonuclar = hat.temelModelleriKarsilastir()
    for ad, metrikler in temelSonuclar.items():
        print(f"{ad}: AUC={metrikler['auc']:.4f}, F1={metrikler['f1']:.4f}, "
              f"time={metrikler['sure']} s")

    print("\n--- Optuna optimization ---")
    enIyiParametreler, enIyiCvSkoru = hat.optunaIleOptimizeEt(n_trials=20)
    print(f"Best CV AUC: {enIyiCvSkoru:.4f}")
    yuvarlanmis = {
        ad: round(deger, 4) for ad, deger in enIyiParametreler.items()
    }
    print("Best parameters:")
    print(f"  {yuvarlanmis}")

    testAuc = hat.enIyiModeliEgit()
    print(f"\nTest AUC of the optimized model: {testAuc:.4f}")

if __name__ == "__main__":
    ana()
