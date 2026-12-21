# File: ChapterMiniApp.py
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

class ChurnSiniflandiriciKarsilastirici:
    """Mini application comparing five classifiers on the same dataset."""

    def __init__(self, rastgele_tohum=99):
        self.rastgele_tohum = rastgele_tohum
        self.modeller = {}
        self.cv_sonuclari = {}

    def veri_uret(self, ornek_sayisi=300):
        # Synthetic churn data: sozlesme_suresi, aylik_fatura, sikayet_sayisi
        np.random.seed(self.rastgele_tohum)
        sozlesme_suresi = np.random.randint(1, 60, ornek_sayisi)
        aylik_fatura = np.random.uniform(20, 150, ornek_sayisi)
        sikayet_sayisi = np.random.randint(0, 6, ornek_sayisi)

        churn_etiketi = (
            (sozlesme_suresi < 12).astype(int) * 0.4
            + (sikayet_sayisi >= 3).astype(int) * 0.4
            + (aylik_fatura > 110).astype(int) * 0.2
            + np.random.normal(0, 0.1, ornek_sayisi)
        ) > 0.5
        self.churn_etiketi = churn_etiketi.astype(int)
        self.oznitelik_matrisi = np.column_stack(
            [sozlesme_suresi, aylik_fatura, sikayet_sayisi]
        ).astype(float)
        return self

    def veriyi_bol(self):
        # The test set is split off first and is not used until selection is complete
        X_egitim, X_test, y_egitim, y_test = train_test_split(
            self.oznitelik_matrisi,
            self.churn_etiketi,
            test_size=0.3,
            random_state=self.rastgele_tohum,
        )
        self.X_egitim, self.X_test = X_egitim, X_test
        self.y_egitim, self.y_test = y_egitim, y_test
        return self

    def modelleri_tanimla(self):
        # Scale-sensitive models are kept in a Pipeline with their scaler,
        # so the scaler is re-learned in every cross-validation fold
        tohum = self.rastgele_tohum
        self.modeller = {
            "karar_agaci": DecisionTreeClassifier(
                max_depth=5, min_samples_leaf=8, random_state=tohum
            ),
            "knn": Pipeline([
                ("olcekleme", StandardScaler()),
                ("knn", KNeighborsClassifier(n_neighbors=7)),
            ]),
            "naive_bayes": GaussianNB(),
            "lojistik_regresyon": Pipeline([
                ("olcekleme", StandardScaler()),
                ("lojistik", LogisticRegression(random_state=tohum)),
            ]),
            "svm": Pipeline([
                ("olcekleme", StandardScaler()),
                ("svm", SVC(kernel="rbf", C=1.0, random_state=tohum)),
            ]),
        }
        return self

    def capraz_dogrula(self, kat_sayisi=5):
        # Selection relies only on the cross-validation score on the training set
        for model_adi, model in self.modeller.items():
            skorlar = cross_val_score(
                model, self.X_egitim, self.y_egitim, cv=kat_sayisi
            )
            self.cv_sonuclari[model_adi] = (skorlar.mean(), skorlar.std())
        return self

    def secileni_test_et(self):
        # The test set is consulted only for the selected model, and only once
        self.secilen_model = max(
            self.cv_sonuclari, key=lambda ad: self.cv_sonuclari[ad][0]
        )
        model = self.modeller[self.secilen_model]
        model.fit(self.X_egitim, self.y_egitim)
        self.test_dogrulugu = accuracy_score(self.y_test, model.predict(self.X_test))
        return self

    def rapor_yazdir(self):
        print("=== Churn classifier comparison report ===")
        print("5-fold cross-validation (training set only):")
        for model_adi, (ortalama, sapma) in sorted(
            self.cv_sonuclari.items(), key=lambda oge: oge[1][0], reverse=True
        ):
            print(f"  {model_adi:20s}: {ortalama:.3f} ± {sapma:.3f}")
        print(f"\nSelected model: {self.secilen_model}")
        print(f"Test accuracy (single evaluation): {self.test_dogrulugu:.3f}")

def main():
    # Flow: generate data -> split -> define -> cross-validate -> test -> report
    uygulama = ChurnSiniflandiriciKarsilastirici(rastgele_tohum=99)
    uygulama.veri_uret(ornek_sayisi=300).veriyi_bol().modelleri_tanimla()
    uygulama.capraz_dogrula().secileni_test_et().rapor_yazdir()

if __name__ == "__main__":
    main()
