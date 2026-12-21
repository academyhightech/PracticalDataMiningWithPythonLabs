import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# Data and split from the k-NN code (same seeds)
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

# Scaling and SVM in one Pipeline; we compare the two kernels with the same C
for cekirdek in ["linear", "rbf"]:
    svm_model = Pipeline([
        ("olcekleme", StandardScaler()),
        ("svm", SVC(kernel=cekirdek, C=1.0, random_state=42)),
    ])
    svm_model.fit(X_egitim, y_egitim)
    dogruluk = accuracy_score(y_test, svm_model.predict(X_test))
    svm = svm_model.named_steps["svm"]
    print(
        f"{cekirdek:6s} | test accuracy: {dogruluk:.3f} | "
        f"support vectors: {svm.n_support_.sum()} / {len(X_egitim)} "
        f"(per class {svm.n_support_.tolist()})"
    )

# When the scales differ greatly: total bill (months x TL) is a column in the thousands of units
toplam_fatura = sozlesme_suresi * aylik_fatura
genis_matris = np.column_stack([sozlesme_suresi, aylik_fatura, toplam_fatura])
G_egitim, G_test, gy_egitim, gy_test = train_test_split(
    genis_matris, churn_etiketi, test_size=0.3, random_state=11
)
ham_model = SVC(kernel="rbf", random_state=42).fit(G_egitim, gy_egitim)
olcekli_model = Pipeline([
    ("olcekleme", StandardScaler()),
    ("svm", SVC(kernel="rbf", random_state=42)),
]).fit(G_egitim, gy_egitim)
print(f"3 features, unscaled : {accuracy_score(gy_test, ham_model.predict(G_test)):.3f}")
print(f"3 features, scaled   : {accuracy_score(gy_test, olcekli_model.predict(G_test)):.3f}")

# Raw SVM output: signed score (from the last model in the loop, i.e., RBF)
yeni_musteriler = np.array([[6, 90.0], [40, 90.0]])
skorlar = svm_model.decision_function(yeni_musteriler)
tahminler = svm_model.predict(yeni_musteriler)
for musteri, skor, tahmin in zip(yeni_musteriler, skorlar, tahminler):
    print(
        f"contract={musteri[0]:.0f} months, bill={musteri[1]:.0f} TL -> "
        f"score = {skor:+.3f}, prediction = {tahmin}"
    )
# Output: linear | test accuracy: 0.867 | support vectors: 82 / 175 (per class [41, 41])
# Output: rbf    | test accuracy: 0.947 | support vectors: 52 / 175 (per class [26, 26])
# Output: 3 features, unscaled : 0.747
# Output: 3 features, scaled   : 0.947
# Output: contract=6 months, bill=90 TL -> score = +1.481, prediction = 1
# Output: contract=40 months, bill=90 TL -> score = -1.468, prediction = 0
