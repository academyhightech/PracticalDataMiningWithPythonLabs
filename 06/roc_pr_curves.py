# roc_pr_curves.py
# Plot ROC and PR curves side by side to compare two different
# stories told by the same model

import matplotlib
matplotlib.use("Agg")  # draws to a PNG file without opening a window
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    auc, average_precision_score, precision_recall_curve, roc_auc_score, roc_curve,
)

# Heavily imbalanced churn-like data (7% churn rate)
churn_features, churn_labels = make_classification(
    n_samples=3000, n_features=10, weights=[0.93, 0.07], random_state=33
)
xTrain, xTest, yTrain, yTest = train_test_split(
    churn_features, churn_labels, test_size=0.3, stratify=churn_labels,
    random_state=33
)

model = LogisticRegression(max_iter=500, class_weight="balanced")
model.fit(xTrain, yTrain)
# predict_proba: positive-class probability for each sample
predictedProbabilities = model.predict_proba(xTest)[:, 1]

# FPR/TPR values for the ROC curve
fprValues, tprValues, _ = roc_curve(yTest, predictedProbabilities)
rocAucValue = roc_auc_score(yTest, predictedProbabilities)

# PR curve: AP is a step sum; the trapezoidal area is computed separately
precisionValues, recallValues, _ = precision_recall_curve(
    yTest, predictedProbabilities
)
apValue = average_precision_score(yTest, predictedProbabilities)
trapezoidalPrAuc = auc(recallValues, precisionValues)
positiveRate = yTest.mean()  # random-model baseline for the PR curve

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

axes[0].plot(
    fprValues, tprValues, color="#277BC7", label=f"ROC-AUC={rocAucValue:.3f}"
)
axes[0].plot([0, 1], [0, 1], "--", color="gray", label="Random guess")
axes[0].set_xlabel("False Positive Rate (FPR)")
axes[0].set_ylabel("True Positive Rate (TPR)")
axes[0].set_title("ROC Curve")
axes[0].legend(loc="lower right")

axes[1].plot(
    recallValues, precisionValues, color="#D6356C", drawstyle="steps-post",
    label=f"AP={apValue:.3f}"
)
axes[1].axhline(
    positiveRate, linestyle="--", color="gray",
    label=f"Random guess (positive rate={positiveRate:.3f})"
)
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].set_title("Precision-Recall (PR) Curve")
axes[1].legend(loc="upper right")

plt.tight_layout()
plt.savefig("roc_pr_curves.png", dpi=200)

print(f"ROC-AUC: {rocAucValue:.3f}")
print(f"Average precision (AP): {apValue:.3f}")
print(f"Trapezoidal PR-AUC: {trapezoidalPrAuc:.3f}")
print(f"Positive rate (PR baseline): {positiveRate:.3f}")
# Output:
# ROC-AUC: 0.907
# Average precision (AP): 0.475
# Trapezoidal PR-AUC: 0.467
# Positive rate (PR baseline): 0.072
