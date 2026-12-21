# File: ch13_kara_kutu_onem.py
# Global importance values of the black-box model are computed.
# These values carry no direction information; they show only relative impact.

import pandas as pd

from ch13_kara_kutu_model import egitim_ozellikleri, kara_kutu_modeli

ozellik_onemleri = pd.Series(
    kara_kutu_modeli.feature_importances_,
    index=egitim_ozellikleri.columns
).sort_values(ascending=False)

for ozellik_adi, onem_degeri in ozellik_onemleri.items():
    print(f"{ozellik_adi}: {onem_degeri:.3f}")
