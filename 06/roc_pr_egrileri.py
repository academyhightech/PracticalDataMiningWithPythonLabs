# roc_pr_egrileri.py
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
churnOzellikler, churnEtiketler = make_classification(
    n_samples=3000, n_features=10, weights=[0.93, 0.07], random_state=33
)
xEgitim, xTest, yEgitim, yTest = train_test_split(
    churnOzellikler, churnEtiketler, test_size=0.3, stratify=churnEtiketler,
    random_state=33
)

model = LogisticRegression(max_iter=500, class_weight="balanced")
model.fit(xEgitim, yEgitim)
# predict_proba: positive-class probability for each sample
olasilikTahminleri = model.predict_proba(xTest)[:, 1]

# FPR/TPR values for the ROC curve
fprDegerleri, tprDegerleri, _ = roc_curve(yTest, olasilikTahminleri)
rocAucDegeri = roc_auc_score(yTest, olasilikTahminleri)

# PR curve: AP is a step sum; the trapezoidal area is computed separately
kesinlikDizisi, duyarlilikDizisi, _ = precision_recall_curve(
    yTest, olasilikTahminleri
)
apDegeri = average_precision_score(yTest, olasilikTahminleri)
trapezPrAuc = auc(duyarlilikDizisi, kesinlikDizisi)
pozitifOrani = yTest.mean()  # random-model baseline for the PR curve

sekil, eksenler = plt.subplots(1, 2, figsize=(11, 4.5))

eksenler[0].plot(
    fprDegerleri, tprDegerleri, color="#277BC7", label=f"ROC-AUC={rocAucDegeri:.3f}"
)
eksenler[0].plot([0, 1], [0, 1], "--", color="gray", label="Random guess")
eksenler[0].set_xlabel("False Positive Rate (FPR)")
eksenler[0].set_ylabel("True Positive Rate (TPR)")
eksenler[0].set_title("ROC Curve")
eksenler[0].legend(loc="lower right")

eksenler[1].plot(
    duyarlilikDizisi, kesinlikDizisi, color="#D6356C", drawstyle="steps-post",
    label=f"AP={apDegeri:.3f}"
)
eksenler[1].axhline(
    pozitifOrani, linestyle="--", color="gray",
    label=f"Random guess (positive rate={pozitifOrani:.3f})"
)
eksenler[1].set_xlabel("Recall")
eksenler[1].set_ylabel("Precision")
eksenler[1].set_title("Precision-Recall (PR) Curve")
eksenler[1].legend(loc="upper right")

plt.tight_layout()
plt.savefig("roc_pr_egrileri.png", dpi=200)

print(f"ROC-AUC: {rocAucDegeri:.3f}")
print(f"Average precision (AP): {apDegeri:.3f}")
print(f"Trapezoidal PR-AUC: {trapezPrAuc:.3f}")
print(f"Positive rate (PR baseline): {pozitifOrani:.3f}")
# Output:
# ROC-AUC: 0.907
# Average precision (AP): 0.475
# Trapezoidal PR-AUC: 0.467
# Positive rate (PR baseline): 0.072
