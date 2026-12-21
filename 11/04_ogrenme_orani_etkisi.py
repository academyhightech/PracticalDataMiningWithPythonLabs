from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

ozellikMatrisi, hedefEtiket = make_classification(
    n_samples=3000, n_features=15, n_informative=8, random_state=42
)
egitimX, dogrulamaX, egitimY, dogrulamaY = train_test_split(
    ozellikMatrisi, hedefEtiket, test_size=0.25, random_state=42
)

# We try different learning rates while keeping the number of trees fixed
ogrenmeOraniListesi = [0.01, 0.05, 0.1, 0.3, 0.5]
sonucListesi = []

for oran in ogrenmeOraniListesi:
    model = XGBClassifier(
        n_estimators=150, max_depth=4, learning_rate=oran,
        eval_metric="logloss", random_state=42,
    )
    model.fit(egitimX, egitimY)

    # The AUC score is computed from the probability predictions
    olasilikTahmini = model.predict_proba(dogrulamaX)[:, 1]
    aucSkoru = roc_auc_score(dogrulamaY, olasilikTahmini)
    sonucListesi.append((oran, aucSkoru))
    print(f"learning_rate={oran:<5} -> validation AUC={aucSkoru:.4f}")
