# File: 02_xgboost_classification.py
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from xgboost import XGBClassifier

# Generate a synthetic dataset resembling churn data, close to imbalanced
feature_matrix, target_label = make_classification(
    n_samples=2000,
    n_features=12,
    n_informative=6,
    weights=[0.75, 0.25],
    random_state=42,
)

trainX, testX, trainY, testY = train_test_split(
    feature_matrix, target_label, test_size=0.25, stratify=target_label, random_state=42
)

# XGBoost classifier: shallow trees, moderate learning rate
xgbModel = XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.1,
    subsample=0.8,
    eval_metric="logloss",
    random_state=42,
    n_jobs=1,  # row sampling depends on the thread count; 1 is reproducible
)
xgbModel.fit(trainX, trainY)

predictions = xgbModel.predict(testX)
accuracy = accuracy_score(testY, predictions)
print(f"Test accuracy: {accuracy:.4f}")
print(classification_report(testY, predictions, digits=3))

# Feature importance levels (top 3, from largest to smallest)
importanceOrder = xgbModel.feature_importances_.argsort()[::-1][:3]
for index in importanceOrder:
    print(f"feature_{index}: {xgbModel.feature_importances_[index]:.4f}")
