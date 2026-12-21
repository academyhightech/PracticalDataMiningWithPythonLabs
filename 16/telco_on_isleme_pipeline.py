from pathlib import Path

import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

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

# Preprocessing and the model live in a single Pipeline; both are refit in every fold.
# If SMOTE is requested, it is added as a step that runs only on the training folds.
def pipeline_olustur(model, smote: bool = False) -> Pipeline:
    on_isleme = ColumnTransformer([
        ("sayisal", StandardScaler(), SAYISAL),
        ("kategorik", OneHotEncoder(handle_unknown="ignore"), KATEGORIK),
    ])
    adimlar = [("on_isleme", on_isleme)]
    if smote:
        adimlar.append(("smote", SMOTE(random_state=42)))
    adimlar.append(("model", model))
    return Pipeline(adimlar)

veri = pd.read_csv(veri_yolunu_bul("telco_churn_synthetic.csv"))
hedef = (veri["Churn"] == "Yes").astype(int)
x_egitim, x_test, y_egitim, y_test = train_test_split(
    veri[SAYISAL + KATEGORIK], hedef, test_size=0.25, stratify=hedef,
    random_state=42,
)
# The test set is held out here and is not used until the final evaluation.
n_negatif, n_pozitif = (y_egitim == 0).sum(), (y_egitim == 1).sum()
agirlik = n_negatif / n_pozitif
print(f"Training: {len(x_egitim)} customers ({n_pozitif} churned), test: {len(x_test)}")
print(f"scale_pos_weight = {n_negatif} / {n_pozitif} = {agirlik:.2f}")

xgb_ayar = dict(n_estimators=200, max_depth=3, learning_rate=0.05,
                eval_metric="logloss", random_state=42)
adaylar = {
    "Logistic regression": pipeline_olustur(LogisticRegression(max_iter=1000)),
    "XGBoost": pipeline_olustur(XGBClassifier(**xgb_ayar)),
    "XGBoost + scale_pos_weight": pipeline_olustur(
        XGBClassifier(scale_pos_weight=agirlik, **xgb_ayar)),
    "XGBoost + SMOTE": pipeline_olustur(XGBClassifier(**xgb_ayar), smote=True),
}
katlar = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for ad, boru_hatti in adaylar.items():
    puanlar = cross_val_score(boru_hatti, x_egitim, y_egitim, cv=katlar,
                              scoring="average_precision")
    print(f"{ad:<27} PR-AUC (5 folds): {puanlar.mean():.3f} ± {puanlar.std():.3f}")
