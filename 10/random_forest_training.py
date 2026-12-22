# File: random_forest_training.py
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

# Synthetic churn-like dataset (12 features, 800 observations)
features, labels = make_classification(
    n_samples=800, n_features=12, n_informative=8,
    n_redundant=2, weights=[0.75, 0.25], random_state=11
)

trainX, testX, trainY, testY = train_test_split(
    features, labels, test_size=0.25, random_state=11, stratify=labels
)

# Simple hyperparameter sweep: number of trees, feature subset, depth
candidateParams = [
    {"n_estimators": 50, "max_features": "sqrt", "max_depth": None},
    {"n_estimators": 200, "max_features": "sqrt", "max_depth": 10},
    {"n_estimators": 200, "max_features": "log2", "max_depth": None},
]

# Selection is made only with the training set's OOB score; the test set is not touched
oobScores = []
for paramSet in candidateParams:
    randomForest = RandomForestClassifier(
        oob_score=True, random_state=11, **paramSet
    )
    randomForest.fit(trainX, trainY)
    oobScores.append(randomForest.oob_score_)
    print(f"{paramSet} -> OOB: {randomForest.oob_score_:.3f}")

bestIndex = max(range(len(oobScores)), key=lambda i: oobScores[i])
bestParams = candidateParams[bestIndex]
print("Selected (by OOB):", bestParams)

# The test set is used only once, for the selected configuration
bestForest = RandomForestClassifier(random_state=11, **bestParams)
bestForest.fit(trainX, trainY)
print(classification_report(testY, bestForest.predict(testX)))

# Output:
# {'n_estimators': 50, 'max_features': 'sqrt', 'max_depth': None} -> OOB: 0.853
# {'n_estimators': 200, 'max_features': 'sqrt', 'max_depth': 10} -> OOB: 0.857
# {'n_estimators': 200, 'max_features': 'log2', 'max_depth': None} -> OOB: 0.860
# Selected (by OOB): {'n_estimators': 200, 'max_features': 'log2', 'max_depth': None}
#               precision    recall  f1-score   support
#
#            0       0.90      0.98      0.94       149
#            1       0.92      0.67      0.77        51
#
#     accuracy                           0.90       200
#    macro avg       0.91      0.82      0.85       200
# weighted avg       0.90      0.90      0.89       200
