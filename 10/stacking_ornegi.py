from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import roc_auc_score

# Same churn-like data as ch09_kod05: 600 customers, 8 features
ozellikler, etiketler = make_classification(
    n_samples=600, n_features=8, n_informative=5, n_redundant=1, random_state=21
)
egitimX, testX, egitimY, testY = train_test_split(
    ozellikler, etiketler, test_size=0.25, random_state=21, stratify=etiketler
)

# Three base models that reason in fundamentally different ways
temelModeller = [
    ("lr", make_pipeline(StandardScaler(), LogisticRegression())),
    ("rf", RandomForestClassifier(n_estimators=200, random_state=21)),
    ("knn", make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15))),
]
katlar = StratifiedKFold(n_splits=5, shuffle=True, random_state=21)

# The meta-model is trained on the base models' out-of-fold (OOF) probabilities
stackModeli = StackingClassifier(
    estimators=temelModeller,
    final_estimator=LogisticRegression(),
    cv=katlar,
    stack_method="predict_proba",
)
stackModeli.fit(egitimX, egitimY)

# Compare each base model and the ensemble on the same test set
for ad, model in stackModeli.named_estimators_.items():
    auc = roc_auc_score(testY, model.predict_proba(testX)[:, 1])
    print(f"{ad:>8} test AUC: {auc:.3f}")
stackAuc = roc_auc_score(testY, stackModeli.predict_proba(testX)[:, 1])
print(f"{'stacking':>8} test AUC: {stackAuc:.3f}")

# Weights learned by the meta-model: how much does it trust each base model?
agirliklar = stackModeli.final_estimator_.coef_[0]
print("Meta-model weights:",
      {ad: round(float(w), 2) for ad, w in zip(stackModeli.named_estimators_, agirliklar)})

# Why OOF? The random forest's predictions on its own training data are nearly perfect
rf = stackModeli.named_estimators_["rf"]
icAuc = roc_auc_score(egitimY, rf.predict_proba(egitimX)[:, 1])
oofAuc = roc_auc_score(egitimY, cross_val_predict(
    RandomForestClassifier(n_estimators=200, random_state=21),
    egitimX, egitimY, cv=katlar, method="predict_proba")[:, 1])
print(f"RF in-sample AUC: {icAuc:.3f}  |  RF OOF AUC: {oofAuc:.3f}")

# Output:
#       lr test AUC: 0.851
#       rf test AUC: 0.953
#      knn test AUC: 0.946
# stacking test AUC: 0.957
# Meta-model weights: {'lr': -0.3, 'rf': 4.08, 'knn': 3.37}
# RF in-sample AUC: 1.000  |  RF OOF AUC: 0.932
