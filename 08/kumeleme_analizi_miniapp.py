# File: ChapterMiniApp.py
# Purpose: combine the clustering techniques learned in this chapter in a single application
import json

import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score

def kume_dagilimi(etiketler):
    # Convert numpy integers to Python int so the dictionary can be written to JSON
    return {int(k): int((etiketler == k).sum()) for k in sorted(set(etiketler))}

class KumelemeAnaliziUygulamasi:
    """Compares three different clustering approaches on customer data."""

    def __init__(self, veriCercevesi, sayisalKolonlar):
        self.veri = veriCercevesi
        self.sayisalKolonlar = sayisalKolonlar
        self.olceklenmisVeri = None

    def on_isle(self):
        # Standardize the numeric columns and prepare them for clustering
        olcekleyici = StandardScaler()
        self.olceklenmisVeri = olcekleyici.fit_transform(
            self.veri[self.sayisalKolonlar]
        )
        return self.olceklenmisVeri

    def en_iyi_k_bul(self, kAraligi=range(2, 7)):
        # Compare candidate k values by silhouette score
        sonuclar = {}
        for kDegeri in kAraligi:
            model = KMeans(n_clusters=kDegeri, n_init=10, random_state=42)
            etiketler = model.fit_predict(self.olceklenmisVeri)
            skor = silhouette_score(self.olceklenmisVeri, etiketler)
            sonuclar[kDegeri] = round(float(skor), 4)
        return max(sonuclar, key=sonuclar.get), sonuclar

    def kmeans_uygula(self, kDegeri):
        model = KMeans(n_clusters=kDegeri, n_init=10, random_state=42)
        return model.fit_predict(self.olceklenmisVeri)

    def hiyerarsik_uygula(self, kDegeri):
        model = AgglomerativeClustering(n_clusters=kDegeri, linkage="ward")
        return model.fit_predict(self.olceklenmisVeri)

    def dbscan_uygula(self, epsDegeri=0.5, minOrneklem=3):
        # min_samples counts the point itself; in groups of 3-4 people,
        # min_samples=5 leaves no core points and every point becomes noise
        model = DBSCAN(eps=epsDegeri, min_samples=minOrneklem)
        return model.fit_predict(self.olceklenmisVeri)

    def rapor_uret(self):
        # Run all three methods and return a comparative summary
        enIyiK, silhouetteSonuclari = self.en_iyi_k_bul()
        dbscanEtiket = self.dbscan_uygula()
        return {
            "onerilen_k": enIyiK,
            "silhouette_skorlari": silhouetteSonuclari,
            "kmeans_kume_dagilimi": kume_dagilimi(self.kmeans_uygula(enIyiK)),
            "hiyerarsik_kume_dagilimi": kume_dagilimi(self.hiyerarsik_uygula(enIyiK)),
            "dbscan_kume_dagilimi": kume_dagilimi(dbscanEtiket),
            "dbscan_gurultu_sayisi": int((dbscanEtiket == -1).sum()),
        }

def ana_program():
    # Create sample customer data (in a real project, use pd.read_csv)
    ornekVeri = pd.DataFrame({
        "aylik_harcama": [20, 25, 22, 80, 85, 78, 150, 155, 148, 30],
        "hizmet_sayisi": [1, 2, 1, 5, 6, 5, 9, 10, 9, 2],
    })

    uygulama = KumelemeAnaliziUygulamasi(ornekVeri, ["aylik_harcama", "hizmet_sayisi"])
    uygulama.on_isle()
    rapor = uygulama.rapor_uret()

    print("=== Clustering Analysis Report ===")
    print(f"Suggested k: {rapor['onerilen_k']}")
    print(f"Silhouette scores: {rapor['silhouette_skorlari']}")
    print(f"K-Means distribution: {rapor['kmeans_kume_dagilimi']}")
    print(f"Hierarchical distribution: {rapor['hiyerarsik_kume_dagilimi']}")
    print(f"DBSCAN distribution: {rapor['dbscan_kume_dagilimi']}")
    print(f"DBSCAN noise count: {rapor['dbscan_gurultu_sayisi']}")
    gurultu5 = int((uygulama.dbscan_uygula(minOrneklem=5) == -1).sum())
    print(f"DBSCAN noise count with min_samples=5: {gurultu5}")
    print("JSON:", json.dumps(rapor["kmeans_kume_dagilimi"]))

if __name__ == "__main__":
    ana_program()
