# sinif_orani_duyarliligi.py
# How ROC-AUC and average precision (AP) behave as the negative class grows

import numpy as np
from sklearn.metrics import average_precision_score, precision_score, roc_auc_score

rng = np.random.default_rng(42)
pozitifSkor = rng.normal(1.5, 1.0, 300)    # model scores of the 300 churned customers
negatifSkor = rng.normal(0.0, 1.0, 3000)   # model scores of the 3000 retained customers

for carpan in (1, 10):
    # Negatives are duplicated as-is: the score distributions of both classes stay the same
    skorlar = np.concatenate([pozitifSkor, np.tile(negatifSkor, carpan)])
    etiketler = np.concatenate([np.ones(300), np.zeros(3000 * carpan)])
    tahmin = (skorlar >= 1.0).astype(int)  # fixed threshold: score >= 1.0
    print(
        f"Negatives x{carpan:<2} positive rate={etiketler.mean():.3f}  "
        f"ROC-AUC={roc_auc_score(etiketler, skorlar):.3f}  "
        f"AP={average_precision_score(etiketler, skorlar):.3f}  "
        f"precision(threshold 1.0)={precision_score(etiketler, tahmin):.3f}"
    )
# Output:
# Negatives x1  positive rate=0.091  ROC-AUC=0.861  AP=0.436  precision(threshold 1.0)=0.315
# Negatives x10 positive rate=0.010  ROC-AUC=0.861  AP=0.125  precision(threshold 1.0)=0.044
