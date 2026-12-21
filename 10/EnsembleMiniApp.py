# File: EnsembleMiniApp.py
# This application combines all the concepts covered in the chapter
# (bootstrap, bagging, Random Forest, OOB, feature importance) in a single flow.

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score

class TopluluklaChurnAnalizi:
    """Mini application that compares Bagging and Random Forest on a single
    churn-like dataset and reports the OOB score and feature importances."""

    def __init__(self, rastgeleTohum=17):
        self.rastgeleTohum = rastgeleTohum
        self.oznitelikIsimleri = [
            "musteriSuresi_ay", "aylikUcret", "toplamUcret", "sozlesmeTipi",
            "destekCagriSayisi", "faturaOdemeGecikmesi", "internetHizi",
            "hizmetSayisi", "otomatikOdeme", "yasGrubu"
        ]
        self._veriHazirla()

    def _veriHazirla(self):
        # Generate synthetic, imbalanced churn-like data
        ozellikler, etiketler = make_classification(
            n_samples=700, n_features=len(self.oznitelikIsimleri),
            n_informative=6, n_redundant=2, weights=[0.7, 0.3],
            random_state=self.rastgeleTohum
        )
        self.egitimX, self.testX, self.egitimY, self.testY = train_test_split(
            ozellikler, etiketler, test_size=0.3,
            random_state=self.rastgeleTohum, stratify=etiketler
        )

    def bootstrap_ornegi_goster(self):
        # Bootstrap: number of OOB observations in a single draw
        rng = np.random.default_rng(self.rastgeleTohum)
        gozlemIndeksleri = np.arange(len(self.egitimX))
        bootstrapIndeks = rng.choice(
            gozlemIndeksleri, size=len(gozlemIndeksleri), replace=True
        )
        oobIndeks = set(gozlemIndeksleri) - set(bootstrapIndeks)
        print(f"[Bootstrap] Training set size: {len(gozlemIndeksleri)}, "
              f"OOB observations: {len(oobIndeks)} "
              f"(~%{len(oobIndeks)/len(gozlemIndeksleri)*100:.1f})")

    def bagging_vs_tek_agac(self):
        # Bagging: test accuracy of a single tree versus a 60-tree vote
        tekAgac = DecisionTreeClassifier(random_state=self.rastgeleTohum)
        tekAgac.fit(self.egitimX, self.egitimY)
        tekAgacDogruluk = accuracy_score(self.testY, tekAgac.predict(self.testX))

        baggingModeli = BaggingClassifier(
            estimator=DecisionTreeClassifier(), n_estimators=60,
            random_state=self.rastgeleTohum
        )
        baggingModeli.fit(self.egitimX, self.egitimY)
        baggingDogruluk = accuracy_score(self.testY, baggingModeli.predict(self.testX))

        print(
            f"[Bagging] Single tree: {tekAgacDogruluk:.3f}  |  "
            f"Bagging(60): {baggingDogruluk:.3f}"
        )

    def random_forest_egit_ve_dogrula(self):
        # Random Forest: test accuracy and OOB score
        self.ormanModeli = RandomForestClassifier(
            n_estimators=250, max_features="sqrt", oob_score=True,
            random_state=self.rastgeleTohum, n_jobs=-1
        )
        self.ormanModeli.fit(self.egitimX, self.egitimY)
        testDogruluk = self.ormanModeli.score(self.testX, self.testY)
        print(f"[Random Forest] Test accuracy: {testDogruluk:.3f}  |  "
              f"OOB score: {self.ormanModeli.oob_score_:.3f}")

    def oznitelik_onemi_raporla(self, ilkKac=5):
        # Feature importance: top variables by MDI ranking
        onemSkorlari = pd.Series(
            self.ormanModeli.feature_importances_, index=self.oznitelikIsimleri
        ).sort_values(ascending=False)
        print(f"[Feature Importance] Top {ilkKac} features:")
        print(onemSkorlari.head(ilkKac).round(3))

def main():
    analiz = TopluluklaChurnAnalizi(rastgeleTohum=17)
    analiz.bootstrap_ornegi_goster()
    analiz.bagging_vs_tek_agac()
    analiz.random_forest_egit_ve_dogrula()
    analiz.oznitelik_onemi_raporla(ilkKac=5)

if __name__ == "__main__":
    main()

# Output:
# [Bootstrap] Training set size: 490, OOB observations: 172 (~%35.1)
# [Bagging] Single tree: 0.886  |  Bagging(60): 0.900
# [Random Forest] Test accuracy: 0.914  |  OOB score: 0.927
# [Feature Importance] Top 5 features:
# aylikUcret          0.319
# yasGrubu            0.112
# musteriSuresi_ay    0.108
# internetHizi        0.102
# otomatikOdeme       0.093
# dtype: float64
