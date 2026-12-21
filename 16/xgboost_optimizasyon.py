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

def veri_yolunu_bul(dosya_adi: str, en_fazla_derinlik: int = 6) -> Path:
    aday = Path.cwd()
    for _ in range(en_fazla_derinlik):
        olasi_yol = aday / "datasets" / dosya_adi
        if olasi_yol.exists():
            return olasi_yol
        aday = aday.parent
    raise FileNotFoundError(f"'{dosya_adi}' was not found under datasets/.")

SAYISAL = ["tenure", "MonthlyCharges", "TotalCharges"]
KATEGORIK = ["Contract", "InternetService", "TeknikDestek"]
KATLAR = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def pipeline_olustur(model) -> Pipeline:
    on_isleme = ColumnTransformer([
        ("sayisal", StandardScaler(), SAYISAL),
        ("kategorik", OneHotEncoder(handle_unknown="ignore"), KATEGORIK),
    ])
    return Pipeline([("on_isleme", on_isleme), ("model", model)])

def cv_pr_auc(boru_hatti, x, y) -> float:
    return cross_val_score(boru_hatti, x, y, cv=KATLAR,
                           scoring="average_precision").mean()

# Each trial is scored only with 5-fold CV on the training set.
# The test set never enters the search; the chosen model sees it only once.
def amac_fonksiyonu(deneme, x_egitim, y_egitim) -> float:
    model = XGBClassifier(
        n_estimators=deneme.suggest_int("n_estimators", 50, 400),
        max_depth=deneme.suggest_int("max_depth", 2, 6),
        learning_rate=deneme.suggest_float("learning_rate", 0.01, 0.2, log=True),
        subsample=deneme.suggest_float("subsample", 0.6, 1.0),
        min_child_weight=deneme.suggest_int("min_child_weight", 1, 20),
        eval_metric="logloss", random_state=42,
    )
    return cv_pr_auc(pipeline_olustur(model), x_egitim, y_egitim)

veri = pd.read_csv(veri_yolunu_bul("telco_churn_synthetic.csv"))
hedef = (veri["Churn"] == "Yes").astype(int)
x_egitim, x_test, y_egitim, y_test = train_test_split(
    veri[SAYISAL + KATEGORIK], hedef, test_size=0.25, stratify=hedef,
    random_state=42,
)

ornekleyici = optuna.samplers.TPESampler(seed=42, n_startup_trials=3)
calisma = optuna.create_study(direction="maximize", sampler=ornekleyici)
calisma.optimize(lambda d: amac_fonksiyonu(d, x_egitim, y_egitim), n_trials=20)
print(f"Best XGBoost CV PR-AUC: {calisma.best_value:.3f}")
for ad, deger in calisma.best_params.items():
    print(f"  {ad} = {round(deger, 3)}")

taban = pipeline_olustur(LogisticRegression(max_iter=1000))
taban_puani = cv_pr_auc(taban, x_egitim, y_egitim)
print(f"Logistic regression CV PR-AUC: {taban_puani:.3f}")

# Selection is made by CV score; the winner is refit on the full training set.
if calisma.best_value > taban_puani:
    secilen_ad = "XGBoost"
    secilen = pipeline_olustur(XGBClassifier(
        **calisma.best_params, eval_metric="logloss", random_state=42))
else:
    secilen_ad, secilen = "Logistic regression", taban
secilen.fit(x_egitim, y_egitim)
test_puani = average_precision_score(y_test, secilen.predict_proba(x_test)[:, 1])
print(f"Selected model: {secilen_ad}, test PR-AUC (single measurement): {test_puani:.3f}")
