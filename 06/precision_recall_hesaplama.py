# precision_recall_hesaplama.py
# Compute precision and recall for a churn model, and interpret them in terms of business cost

from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, classification_report

# Imbalanced churn-like data
churnOzellikler, churnEtiketler = make_classification(
    n_samples=2500, n_features=8, weights=[0.85, 0.15], random_state=15
)
xEgitim, xTest, yEgitim, yTest = train_test_split(
    churnOzellikler, churnEtiketler, test_size=0.25, stratify=churnEtiketler,
    random_state=15
)

model = LogisticRegression(max_iter=500, class_weight="balanced")
model.fit(xEgitim, yEgitim)
tahminEtiketleri = model.predict(xTest)

# Precision: how many of the positive predictions are correct?
kesinlikDegeri = precision_score(yTest, tahminEtiketleri)
# Recall: how many of the actual churners were captured?
duyarlilikDegeri = recall_score(yTest, tahminEtiketleri)

print(f"Precision: {kesinlikDegeri:.3f}")
print(f"Recall: {duyarlilikDegeri:.3f}")
print(
    classification_report(
        yTest, tahminEtiketleri, target_names=["churn-etmeyen", "churn-eden"]
    )
)
# Output:
# Precision: 0.683
# Recall: 0.896
#                precision    recall  f1-score   support
#
# churn-etmeyen       0.98      0.92      0.95       529
#    churn-eden       0.68      0.90      0.77        96
#
#      accuracy                           0.92       625
#     macro avg       0.83      0.91      0.86       625
#  weighted avg       0.93      0.92      0.92       625
