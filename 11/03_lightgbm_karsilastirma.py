import time
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

# A larger dataset: this makes the time difference measurable
ozellikMatrisi, hedefEtiket = make_classification(
    n_samples=20000, n_features=20, n_informative=10, random_state=42
)
egitimX, testX, egitimY, testY = train_test_split(
    ozellikMatrisi, hedefEtiket, test_size=0.2, random_state=42
)

modelSozlugu = {
    "XGBoost": XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.1,
        eval_metric="logloss", random_state=42,
    ),
    "LightGBM": LGBMClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.1,
        random_state=42, verbose=-1,
    ),
}

# Train each model and record its time and accuracy
for modelAdi, model in modelSozlugu.items():
    baslangicZamani = time.time()
    model.fit(egitimX, egitimY)
    egitimSuresi = time.time() - baslangicZamani

    dogruluk = accuracy_score(testY, model.predict(testX))
    print(f"{modelAdi}: accuracy={dogruluk:.4f}, training time={egitimSuresi:.2f} s")
