# pipeline_cross_validation.py
# The outer test set is set aside first; model selection is done only on the
# development data, with the scaler fit inside each fold

from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

churn_features, churn_labels = make_classification(
    n_samples=2000, n_features=10, weights=[0.85, 0.15], random_state=42
)

# 1) Outer test set: it takes no part in any calculation until selection is done
xDev, xTest, yDev, yTest = train_test_split(
    churn_features, churn_labels, test_size=0.2, stratify=churn_labels,
    random_state=42
)
splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# 2) Correct workflow: the Pipeline fits the scaler only on the training fold each time
meanF1 = {}
for cValue in (0.1, 1.0):
    pipeline = make_pipeline(StandardScaler(), LogisticRegression(C=cValue, max_iter=500))
    foldScores = cross_val_score(
        pipeline, xDev, yDev, cv=splitter, scoring="f1"
    )
    meanF1[cValue] = foldScores.mean()
    print(f"C={cValue}: CV mean F1={foldScores.mean():.3f} "
          f"(std={foldScores.std():.3f})")

# 3) Leaky workflow (for comparison): scaler fit on all the development data
xLeaky = StandardScaler().fit_transform(xDev)
leakyScores = cross_val_score(
    LogisticRegression(C=1.0, max_iter=500), xLeaky, yDev,
    cv=splitter, scoring="f1"
)
print(
    f"Leaky workflow, C=1.0: CV mean F1={leakyScores.mean():.3f}"
)

# 4) Selection: highest mean F1; on a tie, the smaller C
bestC = max(sorted(meanF1), key=lambda c: round(meanF1[c], 3))
finalPipeline = make_pipeline(StandardScaler(), LogisticRegression(C=bestC, max_iter=500))
finalPipeline.fit(xDev, yDev)  # refit on all the development data

# 5) The outer test set is opened only once
testF1 = f1_score(yTest, finalPipeline.predict(xTest))
print(f"Selected C={bestC}; outer test F1={testF1:.3f}")
# Output:
# C=0.1: CV mean F1=0.761 (std=0.033)
# C=1.0: CV mean F1=0.767 (std=0.030)
# Leaky workflow, C=1.0: CV mean F1=0.767
# Selected C=1.0; outer test F1=0.770
