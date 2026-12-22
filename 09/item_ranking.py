import numpy as np

# Columns: bread, milk, eggs, tea, coffee
orders = np.array([[1, 0, 0, 1, 0],
                   [1, 1, 1, 0, 0],
                   [1, 1, 1, 0, 0],
                   [0, 1, 0, 1, 1],
                   [0, 0, 0, 1, 1]])
norm = np.linalg.norm(orders, axis=0)
unit = orders / np.where(norm == 0, 1, norm)
similarity = unit.T @ unit
scores = orders[0] @ similarity
scores[orders[0] > 0] = -np.inf
ranked = np.argsort(-scores, kind="stable")
top = ranked[:2]
future = {1, 2}
hits = len(set(top) & future)
print(top.tolist(), hits / len(top), hits / len(future))
