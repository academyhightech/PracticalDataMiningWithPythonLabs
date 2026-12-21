from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

# Synthetic churn-like dataset (12 features, 800 observations)
ozellikler, etiketler = make_classification(
    n_samples=800, n_features=12, n_informative=8,
    n_redundant=2, weights=[0.75, 0.25], random_state=11
)

egitimX, testX, egitimY, testY = train_test_split(
    ozellikler, etiketler, test_size=0.25, random_state=11, stratify=etiketler
)

# Simple hyperparameter sweep: number of trees, feature subset, depth
adayParametreler = [
    {"n_estimators": 50, "max_features": "sqrt", "max_depth": None},
    {"n_estimators": 200, "max_features": "sqrt", "max_depth": 10},
    {"n_estimators": 200, "max_features": "log2", "max_depth": None},
]

# Selection is made only with the training set's OOB score; the test set is not touched
oobSkorlari = []
for parametreSeti in adayParametreler:
    rastgeleOrman = RandomForestClassifier(
        oob_score=True, random_state=11, **parametreSeti
    )
    rastgeleOrman.fit(egitimX, egitimY)
    oobSkorlari.append(rastgeleOrman.oob_score_)
    print(f"{parametreSeti} -> OOB: {rastgeleOrman.oob_score_:.3f}")

enIyiIndeks = max(range(len(oobSkorlari)), key=lambda i: oobSkorlari[i])
enIyiParametreler = adayParametreler[enIyiIndeks]
print("Selected (by OOB):", enIyiParametreler)

# The test set is used only once, for the selected configuration
enIyiOrman = RandomForestClassifier(random_state=11, **enIyiParametreler)
enIyiOrman.fit(egitimX, egitimY)
print(classification_report(testY, enIyiOrman.predict(testX)))

# Output:
# {'n_estimators': 50, 'max_features': 'sqrt', 'max_depth': None} -> OOB: 0.853
# {'n_estimators': 200, 'max_features': 'sqrt', 'max_depth': 10} -> OOB: 0.857
# {'n_estimators': 200, 'max_features': 'log2', 'max_depth': None} -> OOB: 0.860
# Selected (by OOB): {'n_estimators': 200, 'max_features': 'log2', 'max_depth': None}
#               precision    recall  f1-score   support
#
#            0       0.90      0.98      0.94       149
#            1       0.92      0.67      0.77        51
#
#     accuracy                           0.90       200
#    macro avg       0.91      0.82      0.85       200
# weighted avg       0.90      0.90      0.89       200
