# File: bagging_comparison.py
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier
from sklearn.metrics import accuracy_score

# We generate a synthetic classification dataset resembling churn
features, labels = make_classification(
    n_samples=500, n_features=10, n_informative=6,
    n_redundant=2, random_state=7
)

# We compare the accuracy variance of a single tree and bagging
# across different random_state values
singleTreeAccuracies = []
baggingAccuracies = []

for splitSeed in range(10):
    trainX, testX, trainY, testY = train_test_split(
        features, labels, test_size=0.3, random_state=splitSeed
    )

    # Single decision tree: unpruned, deep, and high-variance
    singleTree = DecisionTreeClassifier(random_state=splitSeed)
    singleTree.fit(trainX, trainY)
    singleTreeAccuracies.append(accuracy_score(testY, singleTree.predict(testX)))

    # Bagging: 50 trees trained on bootstrap samples and combined by vote
    baggingModel = BaggingClassifier(
        estimator=DecisionTreeClassifier(),
        n_estimators=50, random_state=splitSeed
    )
    baggingModel.fit(trainX, trainY)
    baggingAccuracies.append(accuracy_score(testY, baggingModel.predict(testX)))

print(f"Single tree   -> mean: {np.mean(singleTreeAccuracies):.3f}, "
      f"std dev: {np.std(singleTreeAccuracies):.3f}")
print(f"Bagging(50)-> mean: {np.mean(baggingAccuracies):.3f}, "
      f"std dev: {np.std(baggingAccuracies):.3f}")

# Output:
# Single tree   -> mean: 0.749, std dev: 0.033
# Bagging(50)-> mean: 0.835, std dev: 0.028
