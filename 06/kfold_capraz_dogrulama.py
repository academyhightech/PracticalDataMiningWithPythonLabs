# kfold_capraz_dogrulama.py
# Getting a more stable score than a single split with 5-fold cross-validation

import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    KFold, StratifiedKFold, cross_val_score, train_test_split
)
from sklearn.metrics import f1_score

churnOzellikler, churnEtiketler = make_classification(
    n_samples=2000, n_features=10, weights=[0.85, 0.15], random_state=50
)

model = RandomForestClassifier(
    n_estimators=150, class_weight="balanced", random_state=50
)

# Single split: the score depends on how the split happens to fall
xEgitim, xTest, yEgitim, yTest = train_test_split(
    churnOzellikler, churnEtiketler, test_size=0.25, stratify=churnEtiketler,
    random_state=50
)
model.fit(xEgitim, yEgitim)
tekBolunmeSkoru = f1_score(yTest, model.predict(xTest))

# 5-fold cross-validation that keeps the class ratio in every fold
katlayiciStratified = StratifiedKFold(n_splits=5, shuffle=True, random_state=50)
katSkorlariStratified = cross_val_score(
    model, churnOzellikler, churnEtiketler, cv=katlayiciStratified, scoring="f1"
)

# Plain K-Fold, which does not keep the class ratio, for comparison
katlayiciBasit = KFold(n_splits=5, shuffle=True, random_state=50)
katSkorlariBasit = cross_val_score(
    model, churnOzellikler, churnEtiketler, cv=katlayiciBasit, scoring="f1"
)

print(f"Single split F1: {tekBolunmeSkoru:.3f}")
print(
    f"StratifiedKFold mean F1: {katSkorlariStratified.mean():.3f} "
    f"(std={katSkorlariStratified.std():.3f})"
)
print(
    f"Plain KFold mean F1: {katSkorlariBasit.mean():.3f} "
    f"(std={katSkorlariBasit.std():.3f})"
)
# Output:
# Single split F1: 0.870
# StratifiedKFold mean F1: 0.890 (std=0.013)
# Plain KFold mean F1: 0.890 (std=0.030)
