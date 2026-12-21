import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier

# Churn-like names for readability (the columns are synthetic and have no meaning)
oznitelikIsimleri = [
    "musteriSuresi_ay", "aylikUcret", "toplamUcret", "sozlesmeTipi",
    "internetHizi", "destekCagriSayisi", "faturaOdemeGecikmesi",
    "hizmetSayisi"
]
ozellikler, etiketler = make_classification(
    n_samples=600, n_features=len(oznitelikIsimleri),
    n_informative=5, n_redundant=1, random_state=21
)

# Train the random forest
ormanModeli = RandomForestClassifier(n_estimators=250, random_state=21)
ormanModeli.fit(ozellikler, etiketler)

# Name the feature importances with a pandas Series and sort them from largest to smallest
onemSkorlari = pd.Series(
    ormanModeli.feature_importances_, index=oznitelikIsimleri
).sort_values(ascending=False)

print("Feature importance ranking:")
print(onemSkorlari.round(3))

# Output:
# Feature importance ranking:
# hizmetSayisi            0.176
# faturaOdemeGecikmesi    0.174
# internetHizi            0.150
# destekCagriSayisi       0.142
# musteriSuresi_ay        0.135
# toplamUcret             0.121
# aylikUcret              0.055
# sozlesmeTipi            0.048
# dtype: float64
