# accuracy_paradoksu_demo.py
# Compare the accuracy of a dummy classifier with a real model

from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score

# Heavily imbalanced churn-like data (8% churn rate)
churnOzellikler, churnEtiketler = make_classification(
    n_samples=3000, n_features=6, weights=[0.92, 0.08], random_state=7
)
xEgitim, xTest, yEgitim, yTest = train_test_split(
    churnOzellikler, churnEtiketler, test_size=0.3, stratify=churnEtiketler,
    random_state=7
)

# Dummy model: always predicts the most frequent class ("will not churn")
safModel = DummyClassifier(strategy="most_frequent")
safModel.fit(xEgitim, yEgitim)
safTahmin = safModel.predict(xTest)

# Real model: logistic regression
gercekModel = LogisticRegression(max_iter=500)
gercekModel.fit(xEgitim, yEgitim)
gercekTahmin = gercekModel.predict(xTest)

print(f"Dummy model accuracy: {accuracy_score(yTest, safTahmin):.3f}")
print(f"Dummy model recall (churn class): {recall_score(yTest, safTahmin):.3f}")
print(f"Real model accuracy: {accuracy_score(yTest, gercekTahmin):.3f}")
print(f"Real model recall (churn class): {recall_score(yTest, gercekTahmin):.3f}")
# Output:
# Dummy model accuracy: 0.916
# Dummy model recall (churn class): 0.000
# Real model accuracy: 0.939
# Real model recall (churn class): 0.395
