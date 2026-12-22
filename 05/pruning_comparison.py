import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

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

# We compare training and test accuracy for different max_depth values
depth_range = range(1, 15)
train_accuracies = []
test_accuracies = []

for depth in depth_range:
    model = DecisionTreeClassifier(max_depth=depth, random_state=7)
    model.fit(X_train, y_train)
    train_accuracies.append(accuracy_score(y_train, model.predict(X_train)))
    test_accuracies.append(accuracy_score(y_test, model.predict(X_test)))

# We compare the unpruned (overgrown) tree with the tree constrained by
# min_samples_leaf
unpruned_tree = DecisionTreeClassifier(random_state=7)
unpruned_tree.fit(X_train, y_train)
pruned_tree = DecisionTreeClassifier(min_samples_leaf=10, random_state=7)
pruned_tree.fit(X_train, y_train)

print(
    f"Unpruned tree depth: {unpruned_tree.get_depth()}, "
    f"test accuracy: {accuracy_score(y_test, unpruned_tree.predict(X_test)):.3f}"
)
print(
    f"Pruned tree depth: {pruned_tree.get_depth()}, "
    f"test accuracy: {accuracy_score(y_test, pruned_tree.predict(X_test)):.3f}"
)
# Output: Unpruned tree depth: 18, test accuracy: 0.733
# Output: Pruned tree depth: 6, test accuracy: 0.733

# As max_depth increases, training accuracy keeps rising, but test accuracy does not
plt.figure(figsize=(7, 4.5))
plt.plot(
    list(depth_range), train_accuracies, marker="o", label="Training accuracy"
)
plt.plot(list(depth_range), test_accuracies, marker="s", label="Test accuracy")
plt.xlabel("max_depth (tree depth)")
plt.ylabel("Accuracy rate")
plt.title("Overfitting: training and test accuracy diverge as depth increases")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("pruning_plot.png", dpi=110)
# Result: the plot is saved to pruning_plot.png (Figure 5.1).
