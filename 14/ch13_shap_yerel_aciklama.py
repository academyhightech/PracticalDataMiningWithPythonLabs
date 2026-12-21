# File: ch13_shap_yerel_aciklama.py
# The churn prediction for a single customer is explained with SHAP contributions.
# Positive values represent contributions that increase the churn probability.

import pandas as pd
import shap

from ch13_kara_kutu_model import kara_kutu_modeli, test_ozellikleri

aciklayici = shap.Explainer(kara_kutu_modeli)
aciklama = aciklayici(test_ozellikleri)[:, :, 1]

musteri_aciklamasi = aciklama[0]  # first customer in the test set (row 301)
secili_olasilik = kara_kutu_modeli.predict_proba(test_ozellikleri.iloc[[0]])[0, 1]

katki_tablosu = pd.DataFrame({
    "özellik": test_ozellikleri.columns,
    "değer": musteri_aciklamasi.data,
    "shap_katkısı": musteri_aciklamasi.values
}).sort_values("shap_katkısı", ascending=False)

temel_deger = musteri_aciklamasi.base_values
katki_toplami = musteri_aciklamasi.values.sum()
print(f"Churn probability: {secili_olasilik:.4f}")
print(katki_tablosu.to_string(index=False))
print(f"Base value + contributions: {temel_deger:.4f} + {katki_toplami:.4f}"
      f" = {temel_deger + katki_toplami:.4f}")

kuvvet_grafigi = shap.plots.force(musteri_aciklamasi)
shap.save_html("ch13_shap_kuvvet_grafigi.html", kuvvet_grafigi)
