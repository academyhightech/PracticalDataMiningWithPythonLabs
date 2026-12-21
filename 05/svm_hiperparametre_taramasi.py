import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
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

# Scaler inside the Pipeline: in each fold it is learned only from that fold's training portion
svm_boru_hatti = Pipeline([
    ("olcekleme", StandardScaler()),
    ("svm", SVC(kernel="rbf", random_state=42)),
])
parametre_izgarasi = {
    "svm__C": [0.1, 1, 10, 100],
    "svm__gamma": [0.01, 0.1, 1, 10],
}
katlar = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
arama = GridSearchCV(svm_boru_hatti, parametre_izgarasi, cv=katlar, scoring="accuracy")
arama.fit(X_egitim, y_egitim)  # the test set is not used at this stage

# CV accuracy on the training set: rows are C, columns are gamma
sonuclar = arama.cv_results_["mean_test_score"].reshape(4, 4)
print("CV accuracy   gamma=0.01  gamma=0.1  gamma=1  gamma=10")
for c, satir in zip(parametre_izgarasi["svm__C"], sonuclar):
    print(f"C={c:<6}       " + "  ".join(f"{d:8.3f}" for d in satir))
print(f"Best: {arama.best_params_}  CV accuracy: {arama.best_score_:.3f}")

# The test set is consulted only once, for the selected model
test_dogrulugu = accuracy_score(y_test, arama.predict(X_test))
print(f"Test accuracy: {test_dogrulugu:.3f}")
# Output: CV accuracy   gamma=0.01  gamma=0.1  gamma=1  gamma=10
# Output: C=0.1             0.543     0.817     0.943     0.543
# Output: C=1               0.789     0.954     0.960     0.954
# Output: C=10              0.817     0.954     0.937     0.966
# Output: C=100             0.937     0.960     0.966     0.966
# Output: Best: {'svm__C': 100, 'svm__gamma': 1}  CV accuracy: 0.966
# Output: Test accuracy: 1.000
