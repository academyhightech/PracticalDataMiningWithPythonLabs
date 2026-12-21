import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Data and split from the Pruning Strategy Comparison code (same seeds)
np.random.seed(7)
ornek_sayisi = 300
sozlesme_suresi = np.random.randint(1, 60, ornek_sayisi)
sikayet_sayisi = np.random.randint(0, 6, ornek_sayisi)
churn_etiketi = (
    (sozlesme_suresi < 12).astype(int) * 0.5
    + (sikayet_sayisi >= 3).astype(int) * 0.5
    + np.random.normal(0, 0.2, ornek_sayisi)
) > 0.5
churn_etiketi = churn_etiketi.astype(int)
oznitelik_matrisi = np.column_stack([sozlesme_suresi, sikayet_sayisi])
X_egitim, X_test, y_egitim, y_test = train_test_split(
    oznitelik_matrisi, churn_etiketi, test_size=0.3, random_state=7
)

# 1) Weakest-link sequence of the fully grown tree: each α corresponds to a subtree
budama_yolu = DecisionTreeClassifier(random_state=7).cost_complexity_pruning_path(
    X_egitim, y_egitim
)
aday_alfalar = budama_yolu.ccp_alphas[:-1]  # the last α leaves only the root

# 2) 5-fold cross-validation for each α; only the training set is used
cv_ortalamalari = [
    cross_val_score(
        DecisionTreeClassifier(ccp_alpha=alfa, random_state=7),
        X_egitim, y_egitim, cv=5,
    ).mean()
    for alfa in aday_alfalar
]
en_iyi_sira = int(np.argmax(cv_ortalamalari))
en_iyi_alfa = aday_alfalar[en_iyi_sira]

# 3) Refit on the full training set with the selected α; look at the test set once
tam_agac = DecisionTreeClassifier(random_state=7).fit(X_egitim, y_egitim)
budanmis_agac = DecisionTreeClassifier(ccp_alpha=en_iyi_alfa, random_state=7)
budanmis_agac.fit(X_egitim, y_egitim)

print(f"Number of candidate α values: {len(aday_alfalar)}")
print(
    f"Unpruned tree: {tam_agac.get_n_leaves()} leaves, "
    f"CV accuracy {cv_ortalamalari[0]:.3f}"
)
print(
    f"Selected α = {en_iyi_alfa:.4f}: {budanmis_agac.get_n_leaves()} leaves, "
    f"CV accuracy {cv_ortalamalari[en_iyi_sira]:.3f}"
)
test_dogrulugu = accuracy_score(y_test, budanmis_agac.predict(X_test))
print(f"Pruned tree test accuracy (single evaluation): {test_dogrulugu:.3f}")
