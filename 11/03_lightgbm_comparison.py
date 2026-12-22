# File: 03_lightgbm_comparison.py
import time
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

# A larger dataset: this makes the time difference measurable
feature_matrix, target_label = make_classification(
    n_samples=20000, n_features=20, n_informative=10, random_state=42
)
trainX, testX, trainY, testY = train_test_split(
    feature_matrix, target_label, test_size=0.2, random_state=42
)

modelsByName = {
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
for modelName, model in modelsByName.items():
    startTime = time.time()
    model.fit(trainX, trainY)
    trainingTime = time.time() - startTime

    accuracy = accuracy_score(testY, model.predict(testX))
    print(f"{modelName}: accuracy={accuracy:.4f}, training time={trainingTime:.2f} s")
