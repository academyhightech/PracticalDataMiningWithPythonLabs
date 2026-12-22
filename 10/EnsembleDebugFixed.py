# File: EnsembleDebugFixed.py
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

features, labels = make_classification(n_samples=400, n_features=8, random_state=5)

# test_size must be a valid ratio between 0 and 1
trainX, testX, trainY, testY = train_test_split(
    features, labels, test_size=0.25, random_state=5
)

# bootstrap is left enabled so oob_score is meaningful; max_features is spelled correctly
forest_model = RandomForestClassifier(
    n_estimators=100,
    bootstrap=True,
    oob_score=True,
    max_features="sqrt",
    random_state=5
)

# fit() is called first, then feature importances are accessed
forest_model.fit(trainX, trainY)
print(forest_model.feature_importances_.round(3))

# Variable name corrected
accuracy = forest_model.score(testX, testY)
print(f"Accuracy: {accuracy:.3f}")
print(f"OOB score: {forest_model.oob_score_:.3f}")

# Output:
# [0.036 0.04  0.267 0.046 0.224 0.227 0.034 0.127]
# Accuracy: 0.900
# OOB score: 0.920
