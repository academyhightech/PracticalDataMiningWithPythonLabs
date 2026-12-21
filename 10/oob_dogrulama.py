import time
from sklearn.datasets import make_classification
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestClassifier

# Medium-sized synthetic dataset
ozellikler, etiketler = make_classification(
    n_samples=1000, n_features=15, n_informative=10, random_state=3
)

# oob_score=True: out-of-bag observations are automatically used for validation
baslangicZamani = time.time()
ormanModeli = RandomForestClassifier(
    n_estimators=300, oob_score=True, random_state=3, n_jobs=-1
)
ormanModeli.fit(ozellikler, etiketler)
oobSuresi = time.time() - baslangicZamani

print(f"OOB score          : {ormanModeli.oob_score_:.3f}")
print(f"OOB computation time: {oobSuresi:.2f} seconds")

# 5-fold cross-validation for comparison
baslangicZamani = time.time()
cvSkorlari = cross_val_score(
    RandomForestClassifier(n_estimators=300, random_state=3, n_jobs=-1),
    ozellikler, etiketler, cv=5
)
cvSuresi = time.time() - baslangicZamani

print(f"5-fold CV mean     : {cvSkorlari.mean():.3f}")
print(f"CV computation time: {cvSuresi:.2f} seconds")

# Output:
# OOB score          : 0.899
# OOB computation time: 0.27 seconds
# 5-fold CV mean     : 0.896
# CV computation time: 1.33 seconds
