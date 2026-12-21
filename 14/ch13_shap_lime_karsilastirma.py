# File: ch13_shap_lime_karsilastirma.py
# The most influential feature from SHAP and LIME is compared for each test customer.
# Disagreeing customers are listed for human review.

import numpy as np
import shap
from lime.lime_tabular import LimeTabularExplainer

from ch13_kara_kutu_model import (
    ayrilma_olasiliklari, egitim_ozellikleri, kara_kutu_modeli,
    test_ozellikleri
)

ozellik_adlari = test_ozellikleri.columns.tolist()
shap_aciklamasi = shap.Explainer(kara_kutu_modeli)(test_ozellikleri)[:, :, 1]

def lime_aciklamasi(satir):
    """Generates a new LIME explanation for each customer with the same seed (42)."""
    aciklayici = LimeTabularExplainer(
        egitim_ozellikleri.values, feature_names=ozellik_adlari,
        mode="classification", random_state=42
    )
    return aciklayici.explain_instance(
        satir, ayrilma_olasiliklari, num_features=3
    )

uyusmayanlar = []
for sira in range(len(test_ozellikleri)):
    shap_degerleri = shap_aciklamasi.values[sira]
    shap_en_etkili = int(np.argmax(np.abs(shap_degerleri)))
    lime = lime_aciklamasi(test_ozellikleri.iloc[sira].values)
    lime_katsayilari = dict(lime.as_map()[1])
    lime_en_etkili = max(lime_katsayilari, key=lambda j: abs(lime_katsayilari[j]))
    if shap_en_etkili != lime_en_etkili:
        uyusmayanlar.append((sira, shap_degerleri, lime, lime_katsayilari))

print(f"Most influential feature differs: {len(uyusmayanlar)} / {len(test_ozellikleri)}")
ilk_satirlar = [int(test_ozellikleri.index[s]) for s, *_ in uyusmayanlar[:8]]
print("First 8 disagreeing data rows:", ilk_satirlar)

# Example: data row 77 (test position 12)
sira, shap_degerleri, lime, lime_katsayilari = next(
    u for u in uyusmayanlar if test_ozellikleri.index[u[0]] == 77
)
p = kara_kutu_modeli.predict_proba(test_ozellikleri.iloc[[sira]])[0, 1]
print(f"\nCustomer 77: model p = {p:.3f}, LIME surrogate prediction = "
      f"{lime.local_pred[0]:.3f}")
for j, ad in enumerate(ozellik_adlari):
    print(f"{ad:<15} SHAP {shap_degerleri[j]:+.3f}   LIME {lime_katsayilari[j]:+.3f}")
for kural, agirlik in lime.as_list():
    print(f"LIME rule: {kural}: {agirlik:+.3f}")
