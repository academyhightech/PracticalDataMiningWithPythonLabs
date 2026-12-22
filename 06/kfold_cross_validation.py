# kfold_cross_validation.py
# Getting a more stable score than a single split with 5-fold cross-validation

import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    KFold, StratifiedKFold, cross_val_score, train_test_split
)
from sklearn.metrics import f1_score

churn_features, churn_labels = make_classification(
    n_samples=2000, n_features=10, weights=[0.85, 0.15], random_state=50
)

model = RandomForestClassifier(
    n_estimators=150, class_weight="balanced", random_state=50
)

# Single split: the score depends on how the split happens to fall
xTrain, xTest, yTrain, yTest = train_test_split(
    churn_features, churn_labels, test_size=0.25, stratify=churn_labels,
    random_state=50
)
model.fit(xTrain, yTrain)
singleSplitScore = f1_score(yTest, model.predict(xTest))

# 5-fold cross-validation that keeps the class ratio in every fold
stratifiedSplitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=50)
stratifiedFoldScores = cross_val_score(
    model, churn_features, churn_labels, cv=stratifiedSplitter, scoring="f1"
)

# Plain K-Fold, which does not keep the class ratio, for comparison
plainSplitter = KFold(n_splits=5, shuffle=True, random_state=50)
plainFoldScores = cross_val_score(
    model, churn_features, churn_labels, cv=plainSplitter, scoring="f1"
)

print(f"Single split F1: {singleSplitScore:.3f}")
print(
    f"StratifiedKFold mean F1: {stratifiedFoldScores.mean():.3f} "
    f"(std={stratifiedFoldScores.std():.3f})"
)
print(
    f"Plain KFold mean F1: {plainFoldScores.mean():.3f} "
    f"(std={plainFoldScores.std():.3f})"
)
# Output:
# Single split F1: 0.870
# StratifiedKFold mean F1: 0.890 (std=0.013)
# Plain KFold mean F1: 0.890 (std=0.030)
