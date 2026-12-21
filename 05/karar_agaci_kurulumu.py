import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Simplified churn dataset: sozlesme_suresi (months), aylik_fatura (TL),
# sikayet_sayisi
np.random.seed(42)
ornek_sayisi = 200
sozlesme_suresi = np.random.randint(1, 60, ornek_sayisi)
aylik_fatura = np.random.uniform(20, 150, ornek_sayisi)
sikayet_sayisi = np.random.randint(0, 6, ornek_sayisi)

# We simulate the churn label with a simple rule: a short contract and
# a high complaint count increase the churn score, and noise is added on top
churn_etiketi = (
    (sozlesme_suresi < 12).astype(int) * 0.5
    + (sikayet_sayisi >= 3).astype(int) * 0.5
    + np.random.normal(0, 0.15, ornek_sayisi)
) > 0.5
churn_etiketi = churn_etiketi.astype(int)

oznitelik_matrisi = np.column_stack([sozlesme_suresi, aylik_fatura, sikayet_sayisi])

# Split the data into training and test sets
X_egitim, X_test, y_egitim, y_test = train_test_split(
    oznitelik_matrisi, churn_etiketi, test_size=0.25, random_state=42
)

# Build the decision tree; we use the Gini index as the criterion (default)
karar_agaci = DecisionTreeClassifier(criterion="gini", max_depth=4, random_state=42)
karar_agaci.fit(X_egitim, y_egitim)

tahmin_sonuclari = karar_agaci.predict(X_test)
dogruluk_orani = accuracy_score(y_test, tahmin_sonuclari)

print(f"Test accuracy: {dogruluk_orani:.3f}")
print(f"Feature index selected at the root node: {karar_agaci.tree_.feature[0]}")
# Output: Test accuracy: 0.660
# Output: Feature index selected at the root node: 2
