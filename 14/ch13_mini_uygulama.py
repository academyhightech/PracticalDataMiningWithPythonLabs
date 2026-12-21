# File: ChapterMiniApp.py
# A standalone mini application that explains churn predictions with SHAP and LIME.
# The data is generated with the same settings as the chapter's shared data.

import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

OZELLIK_ADLARI = ["tenure", "MonthlyCharges", "TotalCharges"]

class ChurnAciklamaUygulamasi:
    def __init__(self, rastgele_durum=42, oneri_esigi=0.60):
        self.rastgele_durum = rastgele_durum
        self.oneri_esigi = oneri_esigi
        self.model = RandomForestClassifier(
            n_estimators=200, random_state=rastgele_durum
        )

    def veri_hazirla(self):
        # Synthetic data; the scaling is identical to the chapter's first code block.
        ozellik_matrisi, hedef_dizisi = make_classification(
            n_samples=400, n_features=3, n_informative=3, n_redundant=0,
            n_clusters_per_class=1, weights=[0.75, 0.25],
            random_state=self.rastgele_durum
        )
        ozellikler = pd.DataFrame(ozellik_matrisi, columns=OZELLIK_ADLARI)
        ozellikler["tenure"] = (
            ozellikler["tenure"] * 12 + 36
        ).clip(1, 72).round(0)
        ozellikler["MonthlyCharges"] = (
            ozellikler["MonthlyCharges"] * 15 + 65
        ).clip(18, 120).round(2)
        ozellikler["TotalCharges"] = (
            ozellikler["TotalCharges"] * 500 + 2000
        ).clip(0, None).round(2)
        return ozellikler, pd.Series(hedef_dizisi, name="Churn")

    def olasiliklar(self, dizi):
        return self.model.predict_proba(pd.DataFrame(dizi, columns=OZELLIK_ADLARI))

    def calistir(self, test_sirasi=0):
        ozellikler, hedef = self.veri_hazirla()
        egitim_x, test_x, egitim_y, _ = train_test_split(
            ozellikler, hedef, test_size=0.25, stratify=hedef,
            random_state=self.rastgele_durum
        )
        self.model.fit(egitim_x, egitim_y)

        secili_musteri = test_x.iloc[[test_sirasi]]
        ayrilma_olasiligi = self.model.predict_proba(secili_musteri)[0, 1]

        shap_aciklamasi = shap.Explainer(self.model)(secili_musteri)[0, :, 1]
        shap_tablosu = pd.DataFrame({
            "özellik": OZELLIK_ADLARI,
            "değer": shap_aciklamasi.data,
            "SHAP katkısı": shap_aciklamasi.values.round(3)
        }).sort_values("SHAP katkısı", ascending=False)

        lime_aciklayici = LimeTabularExplainer(
            training_data=egitim_x.values,
            feature_names=OZELLIK_ADLARI,
            class_names=["Ayrılmayacak", "Ayrılacak"],
            mode="classification",
            random_state=self.rastgele_durum
        )
        lime_sonucu = lime_aciklayici.explain_instance(
            secili_musteri.iloc[0].values, self.olasiliklar, num_features=3
        )

        print(f"--- Churn XAI report: data row {secili_musteri.index[0]} ---")
        print(f"Churn probability: %{ayrilma_olasiligi * 100:.1f}")
        print(f"SHAP base value: {shap_aciklamasi.base_values:.3f}")
        print("\nSHAP contributions:")
        print(shap_tablosu.to_string(index=False))
        print("\nLIME explanation:")
        for kural, agirlik in lime_sonucu.as_list():
            print(f"- {kural}: {agirlik:.3f}")

        if ayrilma_olasiligi >= self.oneri_esigi:
            print("\nRecommendation: A personalized retention offer "
                  "should be prepared for the customer.")
        else:
            print("\nRecommendation: The customer should be kept on the "
                  "routine monitoring list.")

def main():
    try:
        ChurnAciklamaUygulamasi().calistir()
    except ValueError as hata:
        print(f"Data processing error: {hata}")

if __name__ == "__main__":
    main()
