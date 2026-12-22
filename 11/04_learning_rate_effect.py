# File: 04_learning_rate_effect.py
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

feature_matrix, target_label = make_classification(
    n_samples=3000, n_features=15, n_informative=8, random_state=42
)
trainX, validationX, trainY, validationY = train_test_split(
    feature_matrix, target_label, test_size=0.25, random_state=42
)

# We try different learning rates while keeping the number of trees fixed
learningRates = [0.01, 0.05, 0.1, 0.3, 0.5]
results = []

for rate in learningRates:
    model = XGBClassifier(
        n_estimators=150, max_depth=4, learning_rate=rate,
        eval_metric="logloss", random_state=42,
    )
    model.fit(trainX, trainY)

    # The AUC score is computed from the probability predictions
    probabilities = model.predict_proba(validationX)[:, 1]
    aucScore = roc_auc_score(validationY, probabilities)
    results.append((rate, aucScore))
    print(f"learning_rate={rate:<5} -> validation AUC={aucScore:.4f}")
