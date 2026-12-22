import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score

y = np.array([0, 0, 0, 1, 0, 1, 1, 1])
p = np.array([0.25] * 4 + [0.75] * 4)
sharper = p**2 / (p**2 + (1 - p)**2)
for scores in (p, sharper):
    print(round(roc_auc_score(y, scores), 3),
          round(brier_score_loss(y, scores), 4))
    for mask in (scores < 0.5, scores >= 0.5):
        print(mask.sum(), round(float(scores[mask].mean()), 2),
              y[mask].mean())
