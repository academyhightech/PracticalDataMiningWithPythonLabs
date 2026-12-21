from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from xgboost import XGBClassifier

# Generate a synthetic dataset resembling churn data, close to imbalanced
ozellikMatrisi, hedefEtiket = make_classification(
    n_samples=2000,
    n_features=12,
    n_informative=6,
    weights=[0.75, 0.25],
    random_state=42,
)

egitimX, testX, egitimY, testY = train_test_split(
    ozellikMatrisi, hedefEtiket, test_size=0.25, stratify=hedefEtiket, random_state=42
)

# XGBoost classifier: shallow trees, moderate learning rate
xgbModel = XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.1,
    subsample=0.8,
    eval_metric="logloss",
    random_state=42,
)
xgbModel.fit(egitimX, egitimY)

tahminSonuclari = xgbModel.predict(testX)
dogrulukOrani = accuracy_score(testY, tahminSonuclari)
print(f"Test accuracy: {dogrulukOrani:.4f}")
print(classification_report(testY, tahminSonuclari, digits=3))

# Feature importance levels (top 3, from largest to smallest)
onemSirasi = xgbModel.feature_importances_.argsort()[::-1][:3]
for indeks in onemSirasi:
    print(f"feature_{indeks}: {xgbModel.feature_importances_[indeks]:.4f}")
