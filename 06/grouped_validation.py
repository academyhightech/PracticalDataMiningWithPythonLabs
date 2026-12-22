import numpy as np
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neighbors import KNeighborsClassifier

customer = np.repeat(np.arange(12), 2)
X = customer[:, None]
y = customer % 2

def evaluate(splitter, **kwargs):
    seen, correct = 0, 0
    for train, test in splitter.split(X, y, **kwargs):
        seen += np.isin(customer[test], customer[train]).sum()
        model = KNeighborsClassifier(n_neighbors=1)
        model.fit(X[train], y[train])
        correct += (model.predict(X[test]) == y[test]).sum()
    print(seen, round(float(correct / len(y)), 3))

evaluate(KFold(3, shuffle=True, random_state=42))
evaluate(GroupKFold(3), groups=customer)
