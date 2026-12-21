# File: 07_smotenc_kategorik.py
# Purpose: show that SMOTE creates invalid customers on one-hot columns and compare it
# with SMOTENC. For categorical columns, SMOTENC takes the majority value of the neighbors.

from pathlib import Path

import pandas as pd
from imblearn.over_sampling import SMOTE, SMOTENC
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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
sayisal_ad = ["tenure", "MonthlyCharges", "TotalCharges"]
kategorik_ad = ["Contract", "InternetService", "TeknikDestek"]

# 1) As in the chapter's code: plain SMOTE on the one-hot columns.
ozellikler = pd.concat(
    [veri[sayisal_ad], pd.get_dummies(veri[kategorik_ad], drop_first=True)], axis=1
)
egitim_x, test_x, egitim_y, test_y = train_test_split(
    ozellikler, hedef, test_size=0.30, stratify=hedef, random_state=42
)
dengeli_x, _ = SMOTE(random_state=42).fit_resample(egitim_x, egitim_y)
sentetik = dengeli_x.iloc[len(egitim_x):]
iki_sozlesme = sentetik["Contract_One year"] & sentetik["Contract_Two year"]
iki_internet = sentetik["InternetService_Fiber optic"] & sentetik["InternetService_No"]
gecersiz = int((iki_sozlesme | iki_internet).sum())
print(f"SMOTE: {gecersiz} / {len(sentetik)} synthetic rows carry impossible categories")

# 2) SMOTENC: categorical columns stay raw; encoding happens after resampling.
ham_x = veri[sayisal_ad + kategorik_ad]
egitim_x, test_x, egitim_y, test_y = train_test_split(
    ham_x, hedef, test_size=0.30, stratify=hedef, random_state=42
)
olcekle = ColumnTransformer(
    [("sayisal", StandardScaler(), sayisal_ad)],
    remainder="passthrough", verbose_feature_names_out=False,
).set_output(transform="pandas")
kodla = ColumnTransformer(
    [("kategorik", OneHotEncoder(drop="first"), kategorik_ad)], remainder="passthrough"
)
smotenc_pipeline = Pipeline(steps=[
    ("olcekleme", olcekle),
    ("smotenc", SMOTENC(categorical_features=kategorik_ad, random_state=42)),
    ("kodlama", kodla),
    ("model", LogisticRegression(max_iter=1000, random_state=42)),
])
smotenc_pipeline.fit(egitim_x, egitim_y)
skor = average_precision_score(test_y, smotenc_pipeline.predict_proba(test_x)[:, 1])
print(f"SMOTENC Pipeline PR-AUC: {skor:.3f}")
