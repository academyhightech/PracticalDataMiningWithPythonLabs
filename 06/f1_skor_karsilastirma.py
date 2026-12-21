# f1_skor_karsilastirma.py
# Compare multiple models by F1 score

import pandas as pd
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, precision_score, recall_score

churnOzellikler, churnEtiketler = make_classification(
    n_samples=2500, n_features=10, weights=[0.85, 0.15], random_state=21
)
xEgitim, xTest, yEgitim, yTest = train_test_split(
    churnOzellikler, churnEtiketler, test_size=0.25, stratify=churnEtiketler,
    random_state=21
)

# Three models to compare
modelSozlugu = {
    "LojistikRegresyon": LogisticRegression(max_iter=500, class_weight="balanced"),
    "KararAgaci": DecisionTreeClassifier(
        max_depth=5, class_weight="balanced", random_state=21
    ),
    "RastgeleOrman": RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=21
    ),
}

sonucSatirlari = []
for modelAdi, model in modelSozlugu.items():
    model.fit(xEgitim, yEgitim)
    tahmin = model.predict(xTest)
    sonucSatirlari.append({
        "model": modelAdi,
        "kesinlik": round(precision_score(yTest, tahmin), 3),
        "duyarlilik": round(recall_score(yTest, tahmin), 3),
        "f1_skor": round(f1_score(yTest, tahmin), 3),
    })

sonucTablosu = pd.DataFrame(sonucSatirlari).sort_values("f1_skor", ascending=False)
print(sonucTablosu.to_string(index=False))
# Output:
#             model  kesinlik  duyarlilik  f1_skor
#     RastgeleOrman     0.833       0.885    0.859
#        KararAgaci     0.786       0.844    0.814
# LojistikRegresyon     0.599       0.854    0.704
