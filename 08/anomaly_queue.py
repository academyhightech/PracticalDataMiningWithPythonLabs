import numpy as np
from sklearn.ensemble import IsolationForest

rng = np.random.default_rng(42)
history = rng.normal([50, 5], [6, 1], size=(500, 2))
today = np.array([[51, 5], [48, 5], [85, 14], [52, 6], [15, 1]])
confirmed = np.array([0, 0, 1, 0, 0])
model = IsolationForest(n_estimators=200, random_state=42)
model.fit(history)
risk = -model.score_samples(today)
queue = np.argsort(-risk, kind="stable")[:2]
print(queue.tolist())
print(confirmed[queue].mean(), confirmed[queue].sum() / confirmed.sum())
