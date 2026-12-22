# accuracy_paradox_demo.py
# Compare the accuracy of a dummy classifier with a real model

from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score

# Heavily imbalanced churn-like data (8% churn rate)
churn_features, churn_labels = make_classification(
    n_samples=3000, n_features=6, weights=[0.92, 0.08], random_state=7
)
xTrain, xTest, yTrain, yTest = train_test_split(
    churn_features, churn_labels, test_size=0.3, stratify=churn_labels,
    random_state=7
)

# Dummy model: always predicts the most frequent class ("will not churn")
dummyModel = DummyClassifier(strategy="most_frequent")
dummyModel.fit(xTrain, yTrain)
dummyPredictions = dummyModel.predict(xTest)

# Real model: logistic regression
realModel = LogisticRegression(max_iter=500)
realModel.fit(xTrain, yTrain)
realPredictions = realModel.predict(xTest)

print(f"Dummy model accuracy: {accuracy_score(yTest, dummyPredictions):.3f}")
print(f"Dummy model recall (churn class): {recall_score(yTest, dummyPredictions):.3f}")
print(f"Real model accuracy: {accuracy_score(yTest, realPredictions):.3f}")
print(f"Real model recall (churn class): {recall_score(yTest, realPredictions):.3f}")
# Output:
# Dummy model accuracy: 0.916
# Dummy model recall (churn class): 0.000
# Real model accuracy: 0.939
# Real model recall (churn class): 0.395
