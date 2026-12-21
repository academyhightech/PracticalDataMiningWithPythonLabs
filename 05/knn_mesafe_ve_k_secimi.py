import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

np.random.seed(11)
ornek_sayisi = 250
sozlesme_suresi = np.random.randint(1, 60, ornek_sayisi)
aylik_fatura = np.random.uniform(20, 150, ornek_sayisi)
churn_etiketi = (
    (sozlesme_suresi < 15).astype(int) + (aylik_fatura > 100).astype(int) >= 1
).astype(int)
oznitelik_matrisi = np.column_stack([sozlesme_suresi, aylik_fatura])

X_egitim, X_test, y_egitim, y_test = train_test_split(
    oznitelik_matrisi, churn_etiketi, test_size=0.3, random_state=11
)

# Because k-NN is distance-based, the features are brought to the same scale
olcekleyici = StandardScaler()
X_egitim_olcekli = olcekleyici.fit_transform(X_egitim)
X_test_olcekli = olcekleyici.transform(X_test)

# We compare accuracy across different k values and distance metrics
k_degerleri = [1, 3, 5, 9, 15]
for k in k_degerleri:
    model_oklid = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
    model_oklid.fit(X_egitim_olcekli, y_egitim)
    dogruluk_oklid = accuracy_score(y_test, model_oklid.predict(X_test_olcekli))

    model_manhattan = KNeighborsClassifier(n_neighbors=k, metric="manhattan")
    model_manhattan.fit(X_egitim_olcekli, y_egitim)
    dogruluk_manhattan = accuracy_score(y_test, model_manhattan.predict(X_test_olcekli))

    print(
        f"k={k:2d} | Euclidean accuracy: {dogruluk_oklid:.3f} | "
        f"Manhattan accuracy: {dogruluk_manhattan:.3f}"
    )
# Output: k= 1 | Euclidean accuracy: 0.893 | Manhattan accuracy: 0.893
# Output: k= 3 | Euclidean accuracy: 0.947 | Manhattan accuracy: 0.947
# Output: k= 5 | Euclidean accuracy: 0.933 | Manhattan accuracy: 0.947
# Output: k= 9 | Euclidean accuracy: 0.893 | Manhattan accuracy: 0.920
# Output: k=15 | Euclidean accuracy: 0.907 | Manhattan accuracy: 0.920
