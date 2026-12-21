import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Data and split from the decision tree setup code (same seeds)
np.random.seed(42)
ornek_sayisi = 200
sozlesme_suresi = np.random.randint(1, 60, ornek_sayisi)
aylik_fatura = np.random.uniform(20, 150, ornek_sayisi)
sikayet_sayisi = np.random.randint(0, 6, ornek_sayisi)
churn_etiketi = (
    (sozlesme_suresi < 12).astype(int) * 0.5
    + (sikayet_sayisi >= 3).astype(int) * 0.5
    + np.random.normal(0, 0.15, ornek_sayisi)
) > 0.5
churn_etiketi = churn_etiketi.astype(int)
oznitelik_matrisi = np.column_stack([sozlesme_suresi, aylik_fatura, sikayet_sayisi])
X_egitim, X_test, y_egitim, y_test = train_test_split(
    oznitelik_matrisi, churn_etiketi, test_size=0.25, random_state=42
)

# Scaling and model in a single Pipeline: the scaler sees only the training data
lojistik_model = Pipeline([
    ("olcekleme", StandardScaler()),
    ("lojistik", LogisticRegression(random_state=42)),
])
lojistik_model.fit(X_egitim, y_egitim)
dogruluk_orani = accuracy_score(y_test, lojistik_model.predict(X_test))
print(f"Test accuracy: {dogruluk_orani:.3f}")

# Coefficients are for standardized features: a one-standard-deviation increase
lojistik = lojistik_model.named_steps["lojistik"]
print(f"Intercept β0 = {lojistik.intercept_[0]:+.3f}")
oznitelik_adlari = ["sozlesme_suresi", "aylik_fatura", "sikayet_sayisi"]
for ad, beta in zip(oznitelik_adlari, lojistik.coef_[0]):
    print(f"{ad:16s} β = {beta:+.3f}   exp(β) = {np.exp(beta):.3f}")

# Two new customers: z = β0 + Σ βj·xj, probability = sigmoid(z)
yeni_musteriler = np.array([[6, 90.0, 4], [40, 90.0, 0]])
z_degerleri = lojistik_model.decision_function(yeni_musteriler)
sigmoid = 1 / (1 + np.exp(-z_degerleri))
olasiliklar = lojistik_model.predict_proba(yeni_musteriler)[:, 1]
for z, s, p in zip(z_degerleri, sigmoid, olasiliklar):
    print(f"z = {z:+.3f}  sigmoid(z) = {s:.3f}  predict_proba = {p:.3f}")
