import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif, RFE
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Synthetic churn dataset: 8 features, binary target variable
rastgeleUretici = np.random.default_rng(3)
ornekSayisi = 400
oznitelikCercevesi = pd.DataFrame({
    "aylikUcret": rastgeleUretici.normal(70, 20, ornekSayisi),
    "toplamUcret": rastgeleUretici.normal(2000, 800, ornekSayisi),
    "hizmetSayisi": rastgeleUretici.integers(1, 9, ornekSayisi),
    "musteriKidemAy": rastgeleUretici.integers(1, 60, ornekSayisi),
    "sabitDeger": np.ones(ornekSayisi),  # zero variance, carries no information
    "gurultuluOznitelik": rastgeleUretici.normal(0, 1, ornekSayisi),  # pure noise
    "destekTaleplerinSayisi": rastgeleUretici.integers(0, 10, ornekSayisi),
    "odemeGecikmesi": rastgeleUretici.integers(0, 5, ornekSayisi),
})
# Target variable is constructed to relate to tenure and support requests
churnHedefi = (
    (oznitelikCercevesi["musteriKidemAy"] < 12).astype(int)
    | (oznitelikCercevesi["destekTaleplerinSayisi"] > 6).astype(int)
)

# 1) Filter method - Variance threshold: removes constant/near-constant columns
varyansFiltresi = VarianceThreshold(threshold=0.01)
varyansFiltresi.fit(oznitelikCercevesi)
varyansSecilenSutunlar = oznitelikCercevesi.columns[varyansFiltresi.get_support()]
elenenSutunlar = oznitelikCercevesi.columns[~varyansFiltresi.get_support()]
print("Columns removed by variance threshold:", list(elenenSutunlar))
# The next steps work with the table after the constant column is removed
filtreliCerceve = oznitelikCercevesi[varyansSecilenSutunlar]

# 2) Filter method - F-score: each column's individual relationship with the target
fSkorlari, _ = f_classif(filtreliCerceve, churnHedefi)
fSkorTablosu = pd.Series(fSkorlari, index=filtreliCerceve.columns)
print("F-scores (highest to lowest):")
print(fSkorTablosu.sort_values(ascending=False).round(2).to_string())

# There is a large gap between the first two scores and the third: k = 2
secilecekSayi = 2
enIyiSecici = SelectKBest(score_func=f_classif, k=secilecekSayi)
enIyiSecici.fit(filtreliCerceve, churnHedefi)
kBestSecilenSutunlar = filtreliCerceve.columns[enIyiSecici.get_support()]
print("Columns selected by SelectKBest:", list(kBestSecilenSutunlar))

# 3) Wrapper method - RFE: scaling and logistic regression in the same Pipeline
rfeHatti = Pipeline([
    ("olcekleyici", StandardScaler()),
    ("rfe", RFE(
        estimator=LogisticRegression(max_iter=1000),
        n_features_to_select=secilecekSayi,
    )),
])
rfeHatti.fit(filtreliCerceve, churnHedefi)
rfeSecici = rfeHatti.named_steps["rfe"]
rfeSecilenSutunlar = filtreliCerceve.columns[rfeSecici.get_support()]
print("Columns selected by RFE:", list(rfeSecilenSutunlar))

# RFE ranking: 1 = selected; the larger the number, the earlier the column was eliminated
rfeSirasi = pd.Series(rfeSecici.ranking_, index=filtreliCerceve.columns)
print("RFE ranking:")
print(rfeSirasi.sort_values().to_string())
