# File: ch13_shapley_coalition.py
# Computes customer 301's SHAP contributions by hand from coalition values.
# v(S): expected forest prediction when only the features in S are known.

from itertools import permutations

import numpy as np

from ch13_black_box_model import black_box_model, test_features

feature_names = list(test_features.columns)
customer = test_features.iloc[0].to_numpy()  # row 301

def tree_expectation(tree, known_features, node=0):
    """Averages the two branches weighted by sample count when a feature is unknown."""
    left, right = tree.children_left[node], tree.children_right[node]
    if left == -1:  # leaf: churn-class rate
        return tree.value[node, 0, 1]
    feature = tree.feature[node]
    if feature in known_features:
        next_node = left if customer[feature] <= tree.threshold[node] else right
        return tree_expectation(tree, known_features, next_node)
    n = tree.weighted_n_node_samples
    return (n[left] * tree_expectation(tree, known_features, left)
            + n[right] * tree_expectation(tree, known_features, right)) / n[node]

def v(known_features):
    """Coalition value: mean of the expectations over the 200 trees."""
    return np.mean([tree_expectation(t.tree_, set(known_features))
                    for t in black_box_model.estimators_])

print(f"v(∅) = {v([]):.3f}   v(tenure) = {v([0]):.3f}"
      f"   v(all) = {v([0, 1, 2]):.3f}")
print(f"{'Addition order':<40}"
      + "".join(f"{name:>8}" for name in ["tenure", "Monthly", "Total"]))
marginals = []
for order in permutations(range(3)):
    known, row = [], [0.0, 0.0, 0.0]
    for feature in order:
        row[feature] = v(known + [feature]) - v(known)
        known.append(feature)
    marginals.append(row)
    names = " → ".join(feature_names[i] for i in order)
    print(f"{names:<40}" + "".join(f"{m:+8.3f}" for m in row))
print(f"{'Average (Shapley value φ)':<40}"
      + "".join(f"{m:+8.3f}" for m in np.mean(marginals, axis=0)))
