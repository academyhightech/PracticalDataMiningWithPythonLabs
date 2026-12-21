# File: 01_temel_dengesiz_model.py
# Purpose: To show that high accuracy can hide the minority class.
# The dataset is synthetic; it is a deliberately intensified variant to show
# the effect of imbalance (the ratio in the main Telco data is ~26.5%).
# Outputs should be interpreted with respect to the churn class.

from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

def veri_yolunu_bul(dosya_adi: str, en_fazla_derinlik: int = 6) -> Path:
    aday = Path.cwd()
    for _ in range(en_fazla_derinlik):
        olasi_yol = aday / "datasets" / dosya_adi
        if olasi_yol.exists():
            return olasi_yol
        aday = aday.parent
    raise FileNotFoundError(f"'{dosya_adi}' not found under datasets/.")

veri = pd.read_csv(veri_yolunu_bul("telco_churn_synthetic_severe.csv"))
hedef = (veri["Churn"] == "Yes").astype(int)
sayisal = veri[["tenure", "MonthlyCharges", "TotalCharges"]]
kategorik = pd.get_dummies(
    veri[["Contract", "InternetService", "TeknikDestek"]], drop_first=True
)
ozellikler = pd.concat([sayisal, kategorik], axis=1)

egitim_ozellikleri, test_ozellikleri, egitim_hedefi, test_hedefi = train_test_split(
    ozellikler, hedef, test_size=0.30, stratify=hedef, random_state=42
)

temel_model = LogisticRegression(max_iter=1000, random_state=42)
temel_model.fit(egitim_ozellikleri, egitim_hedefi)
tahminler = temel_model.predict(test_ozellikleri)

print("Confusion matrix:")
print(confusion_matrix(test_hedefi, tahminler))
# zero_division=0: if there are no positive predictions, precision is printed as 0 (0/0 is undefined).
print(classification_report(test_hedefi, tahminler, digits=3, zero_division=0))
