import math

def compute_gini(class_counts):
    """Computes the Gini index from the class distribution in a node."""
    total = sum(class_counts)
    if total == 0:
        return 0.0
    probabilities = [count / total for count in class_counts]
    return 1 - sum(p ** 2 for p in probabilities)

def compute_entropy(class_counts):
    """Computes the entropy (in bits) from the class distribution in a node."""
    total = sum(class_counts)
    if total == 0:
        return 0.0
    probabilities = [count / total for count in class_counts if count > 0]
    return -sum(p * math.log2(p) for p in probabilities)

# Before the split: 100 customers, 40 churned (churn), 60 retained
parent_node = [40, 60]

# After the split, left branch: short-contract customers (mostly churned)
left_branch = [35, 15]
# After the split, right branch: long-contract customers (mostly retained)
right_branch = [5, 45]

gini_parent = compute_gini(parent_node)
gini_left = compute_gini(left_branch)
gini_right = compute_gini(right_branch)

entropy_parent = compute_entropy(parent_node)
entropy_left = compute_entropy(left_branch)
entropy_right = compute_entropy(right_branch)

# Post-split impurity via weighted average
total_left = sum(left_branch)
total_right = sum(right_branch)
total_samples = total_left + total_right

gini_after_split = (
    (total_left / total_samples) * gini_left + (total_right / total_samples) * gini_right
)
entropy_after_split = (
    (total_left / total_samples) * entropy_left
    + (total_right / total_samples) * entropy_right
)
information_gain = entropy_parent - entropy_after_split

print(
    f"Parent Gini: {gini_parent:.3f}, "
    f"Post-split Gini: {gini_after_split:.3f}"
)
print(
    f"Parent Entropy: {entropy_parent:.3f}, "
    f"Post-split Entropy: {entropy_after_split:.3f}"
)
print(f"Information gain: {information_gain:.3f} bit")
# Output: Parent Gini: 0.480, Post-split Gini: 0.300
# Output: Parent Entropy: 0.971, Post-split Entropy: 0.675
# Output: Information gain: 0.296 bit
