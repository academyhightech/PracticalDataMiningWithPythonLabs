# File: 05_musteri_kaybi_analizi.py
# Purpose: Combine data validation, a leakage-free Pipeline, and metric reporting.
# The strategy is selected based on the minority observation count.
# Output: The model approach and PR-AUC are reported.

from pathlib import Path

import pandas as pd
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def veri_yolunu_bul(dosya_adi: str, en_fazla_derinlik: int = 6) -> Path:
    aday = Path.cwd()
    for _ in range(en_fazla_derinlik):
        olasi_yol = aday / "datasets" / dosya_adi
        if olasi_yol.exists():
            return olasi_yol
        aday = aday.parent
    raise FileNotFoundError(f"'{dosya_adi}' not found under datasets/.")

class MusteriKaybiAnalizi:
    def veri_olustur(self):
        veri = pd.read_csv(veri_yolunu_bul("telco_churn_synthetic_severe.csv"))
        hedef = (veri["Churn"] == "Yes").astype(int)
        sayisal = veri[["tenure", "MonthlyCharges", "TotalCharges"]]
        kategorik = pd.get_dummies(
            veri[["Contract", "InternetService", "TeknikDestek"]], drop_first=True
        )
        ozellikler = pd.concat([sayisal, kategorik], axis=1)
        return ozellikler, hedef

    def model_kur(self, azinlik_sayisi):
        if azinlik_sayisi >= 20:
            return Pipeline(steps=[
                ("olcekleme", StandardScaler()),
                ("smote", SMOTE(random_state=42)),
                ("model", LogisticRegression(max_iter=1000, random_state=42))
            ]), "SMOTE Pipeline"
        return Pipeline(steps=[
            ("olcekleme", StandardScaler()),
            ("model", LogisticRegression(
                class_weight="balanced", max_iter=1000, random_state=42
            ))
        ]), "Class-weight Pipeline"

    def calistir(self):
        ozellikler, hedef = self.veri_olustur()
        if len(ozellikler) != len(hedef):
            raise ValueError("Feature and target row counts must be equal.")

        egitim_x, test_x, egitim_y, test_y = train_test_split(
            ozellikler, hedef, test_size=0.30,
            stratify=hedef, random_state=42
        )
        azinlik_sayisi = int(egitim_y.sum())
        pipeline, yaklasim = self.model_kur(azinlik_sayisi)
        pipeline.fit(egitim_x, egitim_y)

        olasiliklar = pipeline.predict_proba(test_x)[:, 1]
        tahminler = pipeline.predict(test_x)
        pr_auc = average_precision_score(test_y, olasiliklar)

        print(f"Selected approach: {yaklasim}")
        print(f"Training minority count: {azinlik_sayisi}")
        print(f"Test PR-AUC: {pr_auc:.3f}")
        print(classification_report(test_y, tahminler, digits=3))

if __name__ == "__main__":
    MusteriKaybiAnalizi().calistir()
