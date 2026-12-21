import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier
from sklearn.metrics import accuracy_score

# We generate a synthetic classification dataset resembling churn
ozellikler, etiketler = make_classification(
    n_samples=500, n_features=10, n_informative=6,
    n_redundant=2, random_state=7
)

# We compare the accuracy variance of a single tree and bagging
# across different random_state values
tekAgacDogruluklari = []
baggingDogruluklari = []

for durumTohumu in range(10):
    egitimX, testX, egitimY, testY = train_test_split(
        ozellikler, etiketler, test_size=0.3, random_state=durumTohumu
    )

    # Single decision tree: unpruned, deep, and high-variance
    tekAgac = DecisionTreeClassifier(random_state=durumTohumu)
    tekAgac.fit(egitimX, egitimY)
    tekAgacDogruluklari.append(accuracy_score(testY, tekAgac.predict(testX)))

    # Bagging: 50 trees trained on bootstrap samples and combined by vote
    baggingModeli = BaggingClassifier(
        estimator=DecisionTreeClassifier(),
        n_estimators=50, random_state=durumTohumu
    )
    baggingModeli.fit(egitimX, egitimY)
    baggingDogruluklari.append(accuracy_score(testY, baggingModeli.predict(testX)))

print(f"Single tree   -> mean: {np.mean(tekAgacDogruluklari):.3f}, "
      f"std dev: {np.std(tekAgacDogruluklari):.3f}")
print(f"Bagging(50)-> mean: {np.mean(baggingDogruluklari):.3f}, "
      f"std dev: {np.std(baggingDogruluklari):.3f}")

# Output:
# Single tree   -> mean: 0.749, std dev: 0.033
# Bagging(50)-> mean: 0.835, std dev: 0.028
