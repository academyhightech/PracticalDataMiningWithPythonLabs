import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

np.random.seed(23)
ornek_sayisi = 220
sozlesme_suresi = np.random.randint(1, 60, ornek_sayisi)
sikayet_sayisi = np.random.randint(0, 6, ornek_sayisi)
churn_etiketi = (
    (sozlesme_suresi < 15).astype(int) + (sikayet_sayisi >= 3).astype(int) >= 1
).astype(int)
oznitelik_matrisi = np.column_stack([sozlesme_suresi, sikayet_sayisi]).astype(float)

X_egitim, X_test, y_egitim, y_test = train_test_split(
    oznitelik_matrisi, churn_etiketi, test_size=0.3, random_state=23
)

# GaussianNB assumes a normal distribution within each class for numeric features
naive_bayes_modeli = GaussianNB()
naive_bayes_modeli.fit(X_egitim, y_egitim)

tahmin_sonuclari = naive_bayes_modeli.predict(X_test)
dogruluk_orani = accuracy_score(y_test, tahmin_sonuclari)

# We examine the class prior and posterior probabilities for the first test sample
ilk_ornek = X_test[0:1]
sonsal_olasiliklar = naive_bayes_modeli.predict_proba(ilk_ornek)

oncul = naive_bayes_modeli.class_prior_.round(3)
print(f"Test accuracy: {dogruluk_orani:.3f}")
print(f"Class prior probabilities (stayed, churned): {oncul}")
print(f"First sample: {ilk_ornek[0]} (contract duration, complaint count)")
print(f"Posterior for the first sample (stayed, churned): {sonsal_olasiliklar[0].round(3)}")
# Output: Test accuracy: 0.909
# Output: Class prior probabilities (stayed, churned): [0.383 0.617]
# Output: First sample: [18.  1.] (contract duration, complaint count)
# Output: Posterior for the first sample (stayed, churned): [0.815 0.185]
