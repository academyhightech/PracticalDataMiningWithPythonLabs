import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Data and split from the Pruning Strategy Comparison code (same seeds)
np.random.seed(7)
sample_count = 300
contract_months = np.random.randint(1, 60, sample_count)
complaint_count = np.random.randint(0, 6, sample_count)
churn_label = (
    (contract_months < 12).astype(int) * 0.5
    + (complaint_count >= 3).astype(int) * 0.5
    + np.random.normal(0, 0.2, sample_count)
) > 0.5
churn_label = churn_label.astype(int)
feature_matrix = np.column_stack([contract_months, complaint_count])
X_train, X_test, y_train, y_test = train_test_split(
    feature_matrix, churn_label, test_size=0.3, random_state=7
)

# 1) Weakest-link sequence of the fully grown tree: each α corresponds to a subtree
pruning_path = DecisionTreeClassifier(random_state=7).cost_complexity_pruning_path(
    X_train, y_train
)
candidate_alphas = pruning_path.ccp_alphas[:-1]  # the last α leaves only the root

# 2) 5-fold cross-validation for each α; only the training set is used
cv_means = [
    cross_val_score(
        DecisionTreeClassifier(ccp_alpha=alpha, random_state=7),
        X_train, y_train, cv=5,
    ).mean()
    for alpha in candidate_alphas
]
best_index = int(np.argmax(cv_means))
best_alpha = candidate_alphas[best_index]

# 3) Refit on the full training set with the selected α; look at the test set once
full_tree = DecisionTreeClassifier(random_state=7).fit(X_train, y_train)
pruned_tree = DecisionTreeClassifier(ccp_alpha=best_alpha, random_state=7)
pruned_tree.fit(X_train, y_train)

print(f"Number of candidate α values: {len(candidate_alphas)}")
print(
    f"Unpruned tree: {full_tree.get_n_leaves()} leaves, "
    f"CV accuracy {cv_means[0]:.3f}"
)
print(
    f"Selected α = {best_alpha:.4f}: {pruned_tree.get_n_leaves()} leaves, "
    f"CV accuracy {cv_means[best_index]:.3f}"
)
test_accuracy = accuracy_score(y_test, pruned_tree.predict(X_test))
print(f"Pruned tree test accuracy (single evaluation): {test_accuracy:.3f}")
