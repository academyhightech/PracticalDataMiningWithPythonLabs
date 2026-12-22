# File: oob_validation.py
import time
from sklearn.datasets import make_classification
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestClassifier

# Medium-sized synthetic dataset
features, labels = make_classification(
    n_samples=1000, n_features=15, n_informative=10, random_state=3
)

# oob_score=True: out-of-bag observations are automatically used for validation
startTime = time.time()
forest_model = RandomForestClassifier(
    n_estimators=300, oob_score=True, random_state=3, n_jobs=-1
)
forest_model.fit(features, labels)
oobDuration = time.time() - startTime

print(f"OOB score          : {forest_model.oob_score_:.3f}")
print(f"OOB computation time: {oobDuration:.2f} seconds")

# 5-fold cross-validation for comparison
startTime = time.time()
cvScores = cross_val_score(
    RandomForestClassifier(n_estimators=300, random_state=3, n_jobs=-1),
    features, labels, cv=5
)
cvDuration = time.time() - startTime

print(f"5-fold CV mean     : {cvScores.mean():.3f}")
print(f"CV computation time: {cvDuration:.2f} seconds")

# Output:
# OOB score          : 0.899
# OOB computation time: 0.27 seconds
# 5-fold CV mean     : 0.896
# CV computation time: 1.33 seconds
