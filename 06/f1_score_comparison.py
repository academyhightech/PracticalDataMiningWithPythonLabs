# f1_score_comparison.py
# Compare multiple models by F1 score

import pandas as pd
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, precision_score, recall_score

churn_features, churn_labels = make_classification(
    n_samples=2500, n_features=10, weights=[0.85, 0.15], random_state=21
)
xTrain, xTest, yTrain, yTest = train_test_split(
    churn_features, churn_labels, test_size=0.25, stratify=churn_labels,
    random_state=21
)

# Three models to compare
models = {
    "LogisticRegression": LogisticRegression(max_iter=500, class_weight="balanced"),
    "DecisionTree": DecisionTreeClassifier(
        max_depth=5, class_weight="balanced", random_state=21
    ),
    "RandomForest": RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=21
    ),
}

resultRows = []
for modelName, model in models.items():
    model.fit(xTrain, yTrain)
    predictions = model.predict(xTest)
    resultRows.append({
        "model": modelName,
        "precision": round(precision_score(yTest, predictions), 3),
        "recall": round(recall_score(yTest, predictions), 3),
        "f1_score": round(f1_score(yTest, predictions), 3),
    })

resultTable = pd.DataFrame(resultRows).sort_values("f1_score", ascending=False)
print(resultTable.to_string(index=False))
# Output:
#             model  precision  recall  f1_score
#     RandomForest     0.833       0.885    0.859
#        DecisionTree     0.786       0.844    0.814
# LogisticRegression     0.599       0.854    0.704
