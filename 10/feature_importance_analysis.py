# File: feature_importance_analysis.py
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier

# Churn-like names for readability (the columns are synthetic and have no meaning)
featureNames = [
    "tenureMonths", "monthlyCharge", "totalCharge", "contractType",
    "internetSpeed", "supportCallCount", "paymentDelay",
    "serviceCount"
]
features, labels = make_classification(
    n_samples=600, n_features=len(featureNames),
    n_informative=5, n_redundant=1, random_state=21
)

# Train the random forest
forest_model = RandomForestClassifier(n_estimators=250, random_state=21)
forest_model.fit(features, labels)

# Name the feature importances with a pandas Series and sort them from largest to smallest
importanceScores = pd.Series(
    forest_model.feature_importances_, index=featureNames
).sort_values(ascending=False)

print("Feature importance ranking:")
print(importanceScores.round(3))

# Output:
# Feature importance ranking:
# serviceCount        0.176
# paymentDelay        0.174
# internetSpeed       0.150
# supportCallCount    0.142
# tenureMonths        0.135
# totalCharge         0.121
# monthlyCharge       0.055
# contractType        0.048
# dtype: float64
