# precision_recall_computation.py
# Compute precision and recall for a churn model, and interpret them in terms of business cost

from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, classification_report

# Imbalanced churn-like data
churn_features, churn_labels = make_classification(
    n_samples=2500, n_features=8, weights=[0.85, 0.15], random_state=15
)
xTrain, xTest, yTrain, yTest = train_test_split(
    churn_features, churn_labels, test_size=0.25, stratify=churn_labels,
    random_state=15
)

model = LogisticRegression(max_iter=500, class_weight="balanced")
model.fit(xTrain, yTrain)
predictedLabels = model.predict(xTest)

# Precision: how many of the positive predictions are correct?
precisionValue = precision_score(yTest, predictedLabels)
# Recall: how many of the actual churners were captured?
recallValue = recall_score(yTest, predictedLabels)

print(f"Precision: {precisionValue:.3f}")
print(f"Recall: {recallValue:.3f}")
print(
    classification_report(
        yTest, predictedLabels, target_names=["stayed", "churned"]
    )
)
# Output:
# Precision: 0.683
# Recall: 0.896
#                precision    recall  f1-score   support
#
# stayed       0.98      0.92      0.95       529
#    churned       0.68      0.90      0.77        96
#
#      accuracy                           0.92       625
#     macro avg       0.83      0.91      0.86       625
#  weighted avg       0.93      0.92      0.92       625
