# File: 02_smote_sizinti_karsilastirma.py
# Purpose: Compare the incorrect and correct SMOTE ordering.
# SMOTE should run only inside the training set.
# The leaky path's test set is full of synthetic rows; its positive rate is also printed.

from pathlib import Path

import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score
from sklearn.linear_model import LogisticRegression

def veri_yolunu_bul(dosya_adi: str, en_fazla_derinlik: int = 6) -> Path:
    aday = Path.cwd()
    for _ in range(en_fazla_derinlik):
        olasi_yol = aday / "datasets" / dosya_adi
        if olasi_yol.exists():
            return olasi_yol
        aday = aday.parent
    raise FileNotFoundError(f"'{dosya_adi}' was not found under datasets/.")

veri = pd.read_csv(veri_yolunu_bul("telco_churn_synthetic_severe.csv"))
hedef = (veri["Churn"] == "Yes").astype(int)
sayisal = veri[["tenure", "MonthlyCharges", "TotalCharges"]]
kategorik = pd.get_dummies(
    veri[["Contract", "InternetService", "TeknikDestek"]], drop_first=True
)
ozellikler = pd.concat([sayisal, kategorik], axis=1)

# Incorrect order: SMOTE on all the data first, then split.
smote = SMOTE(random_state=42)
hatali_ozellikler, hatali_hedef = smote.fit_resample(ozellikler, hedef)
h_egitim_x, h_test_x, h_egitim_y, h_test_y = train_test_split(
    hatali_ozellikler, hatali_hedef, test_size=0.30, random_state=42
)
hatali_model = LogisticRegression(max_iter=1000).fit(h_egitim_x, h_egitim_y)
hatali_skor = average_precision_score(
    h_test_y, hatali_model.predict_proba(h_test_x)[:, 1]
)

# Correct order: stratified split first, SMOTE on the training set only.
egitim_x, test_x, egitim_y, test_y = train_test_split(
    ozellikler, hedef, test_size=0.30, stratify=hedef, random_state=42
)
dogru_egitim_x, dogru_egitim_y = smote.fit_resample(egitim_x, egitim_y)
dogru_model = LogisticRegression(max_iter=1000).fit(dogru_egitim_x, dogru_egitim_y)
dogru_skor = average_precision_score(test_y, dogru_model.predict_proba(test_x)[:, 1])

# The leaky model's score on the same untouched 600 customers.
ayni_test_skor = average_precision_score(
    test_y, hatali_model.predict_proba(test_x)[:, 1]
)

print(f"Leaky test: {len(h_test_y)} rows, positive rate {h_test_y.mean():.3f}")
print(f"Leak-free test: {len(test_y)} rows, positive rate {test_y.mean():.3f}")
print(f"Leaky PR-AUC (on its own test set): {hatali_skor:.3f}")
print(f"Leak-free PR-AUC: {dogru_skor:.3f}")
print(f"Leaky model, on the leak-free test: {ayni_test_skor:.3f}")
