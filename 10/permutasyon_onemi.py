import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance

# The data and feature names from ch09_kod05 are reused as-is
oznitelikIsimleri = [
    "musteriSuresi_ay", "aylikUcret", "toplamUcret", "sozlesmeTipi",
    "internetHizi", "destekCagriSayisi", "faturaOdemeGecikmesi",
    "hizmetSayisi"
]
ozellikler, etiketler = make_classification(
    n_samples=600, n_features=len(oznitelikIsimleri),
    n_informative=5, n_redundant=1, random_state=21
)

# Add an identifier column unrelated to the target: shuffled values 0-599
musteriNo = np.random.default_rng(21).permutation(len(etiketler))
kimlikliX = np.column_stack([ozellikler, musteriNo])
sutunlar = oznitelikIsimleri + ["musteriNo"]

egitimX, testX, egitimY, testY = train_test_split(
    kimlikliX, etiketler, test_size=0.25, random_state=21, stratify=etiketler
)
ormanModeli = RandomForestClassifier(n_estimators=250, random_state=21)
ormanModeli.fit(egitimX, egitimY)

# Permutation importance: how much does accuracy drop when a column is shuffled on the test set?
permSonucu = permutation_importance(
    ormanModeli, testX, testY, n_repeats=10, random_state=21
)
karsilastirma = pd.DataFrame({
    "MDI": ormanModeli.feature_importances_,
    "permutasyon": permSonucu.importances_mean,
}, index=sutunlar).sort_values("MDI", ascending=False)
print(karsilastirma.round(3))

# Output:
#                         MDI  permutasyon
# hizmetSayisi          0.175        0.072
# internetHizi          0.156        0.117
# faturaOdemeGecikmesi  0.152        0.105
# destekCagriSayisi     0.148        0.053
# musteriSuresi_ay      0.125        0.065
# toplamUcret           0.110        0.032
# aylikUcret            0.046        0.019
# sozlesmeTipi          0.045        0.003
# musteriNo             0.044        0.001
