# ChapterMiniApp.py
# Combines feature engineering, PCA, feature selection, and t-SNE in one pipeline
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.manifold import TSNE

class OznitelikMuhendisligiPipeline:
    # Produces model-ready and visualization-ready output from raw Telco Churn data

    def __init__(self, varyansEsigi=0.90, secilecekOznitelikSayisi=6):
        self.olcekleyici = StandardScaler()
        self.pcaModeli = PCA(n_components=varyansEsigi, random_state=42)
        self.oznitelikSecici = SelectKBest(
            score_func=f_classif, k=secilecekOznitelikSayisi
        )

    def ozellik_turet(self, veri, referansTarih):
        # Derives tenure and ratio features from the raw columns
        veri = veri.copy()
        veri["musteriKidemAy"] = (
            (referansTarih - veri["sozlesmeBaslangic"]).dt.days // 30
        )
        veri["ucretOraniAylikToplam"] = np.where(
            veri["toplamUcret"] > 0,
            veri["aylikUcret"] / veri["toplamUcret"],
            0.0,
        )
        return veri.drop(columns=["sozlesmeBaslangic"])

    def egit(self, egitimVerisi, egitimHedef, referansTarih):
        # All transformations are learned from the training data only
        egitimTuretilmis = self.ozellik_turet(egitimVerisi, referansTarih)
        sayisalSutunlar = egitimTuretilmis.drop(columns=["musteriId"])

        egitimOlcekli = self.olcekleyici.fit_transform(sayisalSutunlar)
        egitimSecili = self.oznitelikSecici.fit_transform(egitimOlcekli, egitimHedef)
        egitimPca = self.pcaModeli.fit_transform(egitimSecili)
        return egitimPca

    def uygula(self, testVerisi, referansTarih):
        # Only the learned transformations are applied to the test data (transform)
        testTuretilmis = self.ozellik_turet(testVerisi, referansTarih)
        sayisalSutunlar = testTuretilmis.drop(columns=["musteriId"])

        testOlcekli = self.olcekleyici.transform(sayisalSutunlar)
        testSecili = self.oznitelikSecici.transform(testOlcekli)
        testPca = self.pcaModeli.transform(testSecili)
        return testPca

    def gorsellestirme_icin_izdusum(self, tumVeri, referansTarih):
        # t-SNE is for visualization only; no training/test split is made
        turetilmis = self.ozellik_turet(tumVeri, referansTarih)
        sayisalSutunlar = turetilmis.drop(columns=["musteriId"])
        olcekli = StandardScaler().fit_transform(sayisalSutunlar)
        return TSNE(
            n_components=2, perplexity=10, random_state=42
        ).fit_transform(olcekli)

def main():
    # Generating synthetic training and test customer data
    rastgeleUretici = np.random.default_rng(21)
    referansTarih = pd.Timestamp("2024-06-01")

    def veri_uret(n):
        return pd.DataFrame({
            "musteriId": [f"M{i:03d}" for i in range(n)],
            "sozlesmeBaslangic": pd.to_datetime("2022-01-01") +
                pd.to_timedelta(rastgeleUretici.integers(0, 900, n), unit="D"),
            "aylikUcret": rastgeleUretici.normal(70, 20, n),
            "toplamUcret": rastgeleUretici.normal(2000, 800, n),
            "hizmetSayisi": rastgeleUretici.integers(1, 9, n),
            "destekTaleplerinSayisi": rastgeleUretici.integers(0, 10, n),
            "odemeGecikmesi": rastgeleUretici.integers(0, 5, n),
        })

    egitimVerisi = veri_uret(300)
    testVerisi = veri_uret(100)
    egitimHedef = (egitimVerisi["destekTaleplerinSayisi"] > 6).astype(int)

    pipeline = OznitelikMuhendisligiPipeline()
    egitimSonucu = pipeline.egit(egitimVerisi, egitimHedef, referansTarih)
    testSonucu = pipeline.uygula(testVerisi, referansTarih)

    print("Training PCA output shape:", egitimSonucu.shape)
    print("Test PCA output shape:", testSonucu.shape)
    # Output:
    # Training PCA output shape: (300, 6)
    # Test PCA output shape: (100, 6)

if __name__ == "__main__":
    main()
