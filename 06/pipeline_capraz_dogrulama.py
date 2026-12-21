# pipeline_capraz_dogrulama.py
# The outer test set is set aside first; model selection is done only on the
# development data, with the scaler fit inside each fold

from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

churnOzellikler, churnEtiketler = make_classification(
    n_samples=2000, n_features=10, weights=[0.85, 0.15], random_state=42
)

# 1) Outer test set: it takes no part in any calculation until selection is done
xGelistirme, xTest, yGelistirme, yTest = train_test_split(
    churnOzellikler, churnEtiketler, test_size=0.2, stratify=churnEtiketler,
    random_state=42
)
katlayici = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# 2) Correct workflow: the Pipeline fits the scaler only on the training fold each time
ortalamaF1 = {}
for cDegeri in (0.1, 1.0):
    hat = make_pipeline(StandardScaler(), LogisticRegression(C=cDegeri, max_iter=500))
    katSkorlari = cross_val_score(
        hat, xGelistirme, yGelistirme, cv=katlayici, scoring="f1"
    )
    ortalamaF1[cDegeri] = katSkorlari.mean()
    print(f"C={cDegeri}: CV mean F1={katSkorlari.mean():.3f} "
          f"(std={katSkorlari.std():.3f})")

# 3) Leaky workflow (for comparison): scaler fit on all the development data
xSizintili = StandardScaler().fit_transform(xGelistirme)
sizintiliSkorlar = cross_val_score(
    LogisticRegression(C=1.0, max_iter=500), xSizintili, yGelistirme,
    cv=katlayici, scoring="f1"
)
print(
    f"Leaky workflow, C=1.0: CV mean F1={sizintiliSkorlar.mean():.3f}"
)

# 4) Selection: highest mean F1; on a tie, the smaller C
enIyiC = max(sorted(ortalamaF1), key=lambda c: round(ortalamaF1[c], 3))
nihaiHat = make_pipeline(StandardScaler(), LogisticRegression(C=enIyiC, max_iter=500))
nihaiHat.fit(xGelistirme, yGelistirme)  # refit on all the development data

# 5) The outer test set is opened only once
testF1 = f1_score(yTest, nihaiHat.predict(xTest))
print(f"Selected C={enIyiC}; outer test F1={testF1:.3f}")
# Output:
# C=0.1: CV mean F1=0.761 (std=0.033)
# C=1.0: CV mean F1=0.767 (std=0.030)
# Leaky workflow, C=1.0: CV mean F1=0.767
# Selected C=1.0; outer test F1=0.770
