# class_ratio_sensitivity.py
# How ROC-AUC and average precision (AP) behave as the negative class grows

import numpy as np
from sklearn.metrics import average_precision_score, precision_score, roc_auc_score

rng = np.random.default_rng(42)
positiveScores = rng.normal(1.5, 1.0, 300)    # model scores of the 300 churned customers
negativeScores = rng.normal(0.0, 1.0, 3000)   # model scores of the 3000 retained customers

for multiplier in (1, 10):
    # Negatives are duplicated as-is: the score distributions of both classes stay the same
    ranking_scores = np.concatenate([positiveScores, np.tile(negativeScores, multiplier)])
    labels = np.concatenate([np.ones(300), np.zeros(3000 * multiplier)])
    predictions = (ranking_scores >= 1.0).astype(int)  # fixed threshold: score >= 1.0
    print(
        f"Negatives x{multiplier:<2} positive rate={labels.mean():.3f}  "
        f"ROC-AUC={roc_auc_score(labels, ranking_scores):.3f}  "
        f"AP={average_precision_score(labels, ranking_scores):.3f}  "
        f"precision(threshold 1.0)={precision_score(labels, predictions):.3f}"
    )
# Output:
# Negatives x1  positive rate=0.091  ROC-AUC=0.861  AP=0.436  precision(threshold 1.0)=0.315
# Negatives x10 positive rate=0.010  ROC-AUC=0.861  AP=0.125  precision(threshold 1.0)=0.044
