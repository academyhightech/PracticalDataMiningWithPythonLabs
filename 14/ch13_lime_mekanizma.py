# File: ch13_lime_mekanizma.py
# Shows LIME's bins, proximity weights and seed stability.

import numpy as np
from lime.lime_tabular import LimeTabularExplainer

from ch13_kara_kutu_model import (
    ayrilma_olasiliklari, egitim_ozellikleri, test_ozellikleri
)

# 1) Bins: each feature is split into four bins based on the training-data quartiles.
ceyrekler = np.percentile(egitim_ozellikleri, [25, 50, 75], axis=0)
for sira, ozellik_adi in enumerate(egitim_ozellikleri.columns):
    sinirlar = " / ".join(f"{c:.2f}" for c in ceyrekler[:, sira])
    print(f"{ozellik_adi}: quartile boundaries {sinirlar}")

# 2) Proximity: in how many features is the sample in a different bin from the customer? d = √(sayı)
genislik = 0.75 * np.sqrt(3)
print(f"Kernel width: {genislik:.3f}")
for farkli in range(4):
    d = np.sqrt(farkli)
    print(f"{farkli} differing bin(s): d = {d:.3f}, "
          f"weight = {np.sqrt(np.exp(-d**2 / genislik**2)):.3f}")

# 3) Stability: range of the tenure coefficient across 11 seeds
musteri = test_ozellikleri.iloc[0].values
for ornek_sayisi in [5000, 50]:
    katsayilar = []
    for tohum in [42, *range(10)]:
        aciklayici = LimeTabularExplainer(
            egitim_ozellikleri.values,
            feature_names=egitim_ozellikleri.columns.tolist(),
            mode="classification", random_state=tohum
        )
        aciklama = aciklayici.explain_instance(
            musteri, ayrilma_olasiliklari,
            num_features=3, num_samples=ornek_sayisi
        )
        katsayilar.append(dict(aciklama.as_map()[1])[0])  # 0 = tenure
    print(f"{ornek_sayisi} samples: tenure coefficient "
          f"{min(katsayilar):.3f} – {max(katsayilar):.3f}")
