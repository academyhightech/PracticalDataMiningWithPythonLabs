# File: 07_06_telco_churn_segmentasyon.py
# Purpose: Customer segmentation on Telco Churn data with K-Means + Silhouette
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

def veri_yolunu_bul(dosya_adi: str, en_fazla_derinlik: int = 6) -> Path:
    aday = Path.cwd()
    for _ in range(en_fazla_derinlik):
        olasi_yol = aday / "datasets" / dosya_adi
        if olasi_yol.exists():
            return olasi_yol
        aday = aday.parent
    raise FileNotFoundError(f"'{dosya_adi}' was not found under datasets/.")

# The data is read from the telco_churn_synthetic dataset in the book's shared
# registry.yaml record (datasets/telco_churn_synthetic.csv).
telcoVerisi = pd.read_csv(veri_yolunu_bul("telco_churn_synthetic.csv"))

# Select numeric and categorical features for clustering (Churn is not used for clustering)
sayisalKolonlar = ["tenure", "MonthlyCharges", "TotalCharges"]
kategorikKolonlar = ["Contract", "InternetService"]

# Safety step: in the original Telco data, TotalCharges may contain blank text;
# rows that cannot be converted to numbers are dropped (this synthetic data has no missing values)
telcoVerisi["TotalCharges"] = pd.to_numeric(
    telcoVerisi["TotalCharges"], errors="coerce"
)
temizVeri = telcoVerisi.dropna(subset=sayisalKolonlar)

# Build the preprocessing pipeline: numeric scaling + categorical one-hot encoding
onIslemeHatti = ColumnTransformer([
    ("sayisal", StandardScaler(), sayisalKolonlar),
    ("kategorik", OneHotEncoder(handle_unknown="ignore"), kategorikKolonlar),
])
islenmisMatris = onIslemeHatti.fit_transform(temizVeri)
print("Processed matrix shape:", islenmisMatris.shape)

# Compare segment counts for k=2..6 using the silhouette score
silhouetteSonuclari = {}
for kDegeri in range(2, 7):
    model = KMeans(n_clusters=kDegeri, n_init=10, random_state=42)
    etiketler = model.fit_predict(islenmisMatris)
    silhouetteSonuclari[kDegeri] = round(
        float(silhouette_score(islenmisMatris, etiketler)), 4)
print("k -> silhouette:", silhouetteSonuclari)

enIyiK = max(silhouetteSonuclari, key=silhouetteSonuclari.get)
print(f"Selected segment count: {enIyiK}, "
      f"silhouette score: {silhouetteSonuclari[enIyiK]:.4f}")

# Train the final model and add the segment labels to the data
nihaiModel = KMeans(n_clusters=enIyiK, n_init=10, random_state=42)
temizVeri = temizVeri.copy()
temizVeri["segment"] = nihaiModel.fit_predict(islenmisMatris)

# Summarize the segment profiles (Churn is used only for interpretation afterward)
segmentOzeti = temizVeri.groupby("segment").agg(
    musteriSayisi=("tenure", "size"),
    ortalamaSure=("tenure", "mean"),
    ortalamaAylikUcret=("MonthlyCharges", "mean"),
    churnOrani=("Churn", lambda x: (x == "Yes").mean()),
)
print(segmentOzeti.round(3))
# Output: Processed matrix shape: (2000, 9)
# Output: k -> silhouette: {2: 0.2797, 3: 0.2661, 4: 0.2256, 5: 0.1996, 6: 0.1993}
# Output: Selected segment count: 2, silhouette score: 0.2797
