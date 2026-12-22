# churn_model_evaluation_miniapp.py
# End-to-end evaluation application that combines all concepts in this chapter

import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    confusion_matrix, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
)

class ChurnModelEvaluator:
    """Evaluates a churn model from the confusion matrix through threshold selection.

    The threshold is chosen on the validation set; the external test set is used only in the final report.
    """

    def __init__(self, model, thresholdCandidates=None):
        self.model = model
        if thresholdCandidates is None:
            thresholdCandidates = np.round(np.arange(0.05, 1.0, 0.05), 2)
        self.thresholdCandidates = thresholdCandidates
        self.threshold = 0.5
        self.results = {}

    def trainAndEvaluate(self, xTrain, yTrain, xValidation, yValidation):
        # 1) Train the model on the training set only
        self.model.fit(xTrain, yTrain)
        probabilities = self.model.predict_proba(xValidation)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)

        # 2) Validation confusion matrix, precision, recall, F1 (threshold 0.5)
        self.results["confusion_matrix"] = confusion_matrix(yValidation, predictions)
        self.results["precision_05"] = precision_score(yValidation, predictions)
        self.results["recall_05"] = recall_score(yValidation, predictions)
        self.results["f1_05"] = f1_score(yValidation, predictions)

        # 3) Threshold-independent summaries: ROC-AUC and average precision (AP)
        self.results["roc_auc"] = roc_auc_score(yValidation, probabilities)
        self.results["ap"] = average_precision_score(yValidation, probabilities)

        # 4) Threshold sweep is done with validation scores, then frozen
        self.threshold, self.results["validation_f1"] = self._findBestThreshold(
            yValidation, probabilities
        )
        return self.results

    def _findBestThreshold(self, yTrue, probabilities):
        bestThreshold, bestF1 = 0.5, 0.0
        for thresholdValue in self.thresholdCandidates:
            thresholdedPredictions = (probabilities >= thresholdValue).astype(int)
            f1Value = f1_score(yTrue, thresholdedPredictions, zero_division=0)
            if f1Value > bestF1:
                bestThreshold, bestF1 = thresholdValue, f1Value
        return float(bestThreshold), bestF1

    def crossValidate(self, xDev, yDev, nFolds=5):
        # 5) StratifiedKFold on the development data only; the external test set is not part of the folds
        splitter = StratifiedKFold(n_splits=nFolds, shuffle=True, random_state=42)
        foldScores = cross_val_score(
            self.model, xDev, yDev, cv=splitter, scoring="f1"
        )
        self.results["kfold_f1_mean"] = round(foldScores.mean(), 3)
        self.results["kfold_f1_std"] = round(foldScores.std(), 3)
        return foldScores

    def testReport(self, xTest, yTest):
        # 6) External test with the frozen threshold: only once
        probabilities = self.model.predict_proba(xTest)[:, 1]
        predictions = (probabilities >= self.threshold).astype(int)
        self.results["test_f1"] = f1_score(yTest, predictions)
        self.results["test_recall"] = recall_score(yTest, predictions)

    def printReport(self):
        s = self.results
        print("=== Churn Model Evaluation Report ===")
        print("Validation confusion matrix (threshold=0.5):")
        print(s["confusion_matrix"])
        print(f"Precision (threshold=0.5): {s['precision_05']:.3f}")
        print(f"Recall (threshold=0.5): {s['recall_05']:.3f}")
        print(f"F1 score (threshold=0.5): {s['f1_05']:.3f}")
        print(f"ROC-AUC: {s['roc_auc']:.3f}")
        print(f"Average precision (AP): {s['ap']:.3f}")
        print(f"Threshold selected on validation: {self.threshold} (F1={s['validation_f1']:.3f})")
        print(
            f"K-Fold mean F1: {s['kfold_f1_mean']} "
            f"(std={s['kfold_f1_std']})"
        )
        print(
            f"External test (threshold={self.threshold}): F1={s['test_f1']:.3f}, "
            f"recall={s['test_recall']:.3f}"
        )

def main():
    # Generate imbalanced, churn-like synthetic data
    churn_features, churn_labels = make_classification(
        n_samples=3000, n_features=12, weights=[0.86, 0.14], random_state=100
    )
    # First set aside the external test set; split the development data into training/validation
    xDev, xTest, yDev, yTest = train_test_split(
        churn_features, churn_labels, test_size=0.2, stratify=churn_labels,
        random_state=100
    )
    xTrain, xValidation, yTrain, yValidation = train_test_split(
        xDev, yDev, test_size=0.25, stratify=yDev,
        random_state=100
    )

    model = LogisticRegression(max_iter=500, class_weight="balanced")
    evaluator = ChurnModelEvaluator(model)
    evaluator.trainAndEvaluate(xTrain, yTrain, xValidation, yValidation)
    evaluator.crossValidate(xDev, yDev)
    evaluator.testReport(xTest, yTest)
    evaluator.printReport()

if __name__ == "__main__":
    main()
# Output:
# === Churn Model Evaluation Report ===
# Validation confusion matrix (threshold=0.5):
# [[473  43]
#  [  7  77]]
# Precision (threshold=0.5): 0.642
# Recall (threshold=0.5): 0.917
# F1 score (threshold=0.5): 0.755
# ROC-AUC: 0.973
# Average precision (AP): 0.905
# Threshold selected on validation: 0.9 (F1=0.850)
# K-Fold mean F1: 0.777 (std=0.017)
# External test (threshold=0.9): F1=0.844, recall=0.765
