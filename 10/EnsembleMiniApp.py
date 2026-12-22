# File: EnsembleMiniApp.py
# This application combines all the concepts covered in the chapter
# (bootstrap, bagging, Random Forest, OOB, feature importance) in a single flow.

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score

class EnsembleChurnAnalysis:
    """Mini application that compares Bagging and Random Forest on a single
    churn-like dataset and reports the OOB score and feature importances."""

    def __init__(self, random_seed=17):
        self.random_seed = random_seed
        self.featureNames = [
            "tenureMonths", "monthlyCharge", "totalCharge", "contractType",
            "supportCallCount", "paymentDelay", "internetSpeed",
            "serviceCount", "autoPay", "ageGroup"
        ]
        self._prepareData()

    def _prepareData(self):
        # Generate synthetic, imbalanced churn-like data
        features, labels = make_classification(
            n_samples=700, n_features=len(self.featureNames),
            n_informative=6, n_redundant=2, weights=[0.7, 0.3],
            random_state=self.random_seed
        )
        self.trainX, self.testX, self.trainY, self.testY = train_test_split(
            features, labels, test_size=0.3,
            random_state=self.random_seed, stratify=labels
        )

    def show_bootstrap_sample(self):
        # Bootstrap: number of OOB observations in a single draw
        rng = np.random.default_rng(self.random_seed)
        observationIndices = np.arange(len(self.trainX))
        bootstrapIndices = rng.choice(
            observationIndices, size=len(observationIndices), replace=True
        )
        oobIndices = set(observationIndices) - set(bootstrapIndices)
        print(f"[Bootstrap] Training set size: {len(observationIndices)}, "
              f"OOB observations: {len(oobIndices)} "
              f"(about {len(oobIndices) / len(observationIndices):.1%})")

    def bagging_vs_single_tree(self):
        # Bagging: test accuracy of a single tree versus a 60-tree vote
        singleTree = DecisionTreeClassifier(random_state=self.random_seed)
        singleTree.fit(self.trainX, self.trainY)
        singleTreeAccuracy = accuracy_score(self.testY, singleTree.predict(self.testX))

        baggingModel = BaggingClassifier(
            estimator=DecisionTreeClassifier(), n_estimators=60,
            random_state=self.random_seed
        )
        baggingModel.fit(self.trainX, self.trainY)
        baggingAccuracy = accuracy_score(self.testY, baggingModel.predict(self.testX))

        print(
            f"[Bagging] Single tree: {singleTreeAccuracy:.3f}  |  "
            f"Bagging(60): {baggingAccuracy:.3f}"
        )

    def train_and_validate_random_forest(self):
        # Random Forest: test accuracy and OOB score
        self.forest_model = RandomForestClassifier(
            n_estimators=250, max_features="sqrt", oob_score=True,
            random_state=self.random_seed, n_jobs=-1
        )
        self.forest_model.fit(self.trainX, self.trainY)
        testAccuracy = self.forest_model.score(self.testX, self.testY)
        print(f"[Random Forest] Test accuracy: {testAccuracy:.3f}  |  "
              f"OOB score: {self.forest_model.oob_score_:.3f}")

    def report_feature_importance(self, topN=5):
        # Feature importance: top variables by MDI ranking
        importanceScores = pd.Series(
            self.forest_model.feature_importances_, index=self.featureNames
        ).sort_values(ascending=False)
        print(f"[Feature Importance] Top {topN} features:")
        print(importanceScores.head(topN).round(3))

def main():
    analysis = EnsembleChurnAnalysis(random_seed=17)
    analysis.show_bootstrap_sample()
    analysis.bagging_vs_single_tree()
    analysis.train_and_validate_random_forest()
    analysis.report_feature_importance(topN=5)

if __name__ == "__main__":
    main()

# Output:
# [Bootstrap] Training set size: 490, OOB observations: 172 (about 35.1%)
# [Bagging] Single tree: 0.886  |  Bagging(60): 0.900
# [Random Forest] Test accuracy: 0.914  |  OOB score: 0.927
# [Feature Importance] Top 5 features:
# monthlyCharge    0.319
# ageGroup         0.112
# tenureMonths     0.108
# internetSpeed    0.102
# autoPay          0.093
# dtype: float64
