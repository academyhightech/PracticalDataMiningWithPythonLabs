# File: permutation_importance_check.py
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance

# The data and feature names from feature_importance_analysis.py are reused as-is
featureNames = [
    "tenureMonths", "monthlyCharge", "totalCharge", "contractType",
    "internetSpeed", "supportCallCount", "paymentDelay",
    "serviceCount"
]
features, labels = make_classification(
    n_samples=600, n_features=len(featureNames),
    n_informative=5, n_redundant=1, random_state=21
)

# Add an identifier column unrelated to the target: shuffled values 0-599
customerNo = np.random.default_rng(21).permutation(len(labels))
featuresWithId = np.column_stack([features, customerNo])
columnNames = featureNames + ["customerNo"]

trainX, testX, trainY, testY = train_test_split(
    featuresWithId, labels, test_size=0.25, random_state=21, stratify=labels
)
forest_model = RandomForestClassifier(n_estimators=250, random_state=21)
forest_model.fit(trainX, trainY)

# Permutation importance: how much does accuracy drop when a column is shuffled on the test set?
permResult = permutation_importance(
    forest_model, testX, testY, n_repeats=10, random_state=21
)
comparison = pd.DataFrame({
    "MDI": forest_model.feature_importances_,
    "permutation": permResult.importances_mean,
}, index=columnNames).sort_values("MDI", ascending=False)
print(comparison.round(3))

# Output:
#                     MDI  permutation
# serviceCount      0.175        0.072
# internetSpeed     0.156        0.117
# paymentDelay      0.152        0.105
# supportCallCount  0.148        0.053
# tenureMonths      0.125        0.065
# totalCharge       0.110        0.032
# monthlyCharge     0.046        0.019
# contractType      0.045        0.003
# customerNo        0.044        0.001
