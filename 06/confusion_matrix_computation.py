# confusion_matrix_computation.py
# Compute and interpret a confusion matrix on synthetic churn-like data

from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib
matplotlib.use("Agg")  # draws to a PNG file without opening a window
import matplotlib.pyplot as plt

# Generate imbalanced synthetic data resembling churn (12% churn rate)
churn_features, churn_labels = make_classification(
    n_samples=2000, n_features=8, weights=[0.88, 0.12], random_state=42
)

# Train/test split
xTrain, xTest, yTrain, yTest = train_test_split(
    churn_features, churn_labels, test_size=0.25, stratify=churn_labels,
    random_state=42
)

# Logistic regression model from Chapter 5
model = LogisticRegression(max_iter=500)
model.fit(xTrain, yTrain)
predictedLabels = model.predict(xTest)

# Compute the confusion matrix: rows=actual, columns=predicted
confusionMatrix = confusion_matrix(yTest, predictedLabels)
trueNegatives, falsePositives, falseNegatives, truePositives = confusionMatrix.ravel()

print(f"True Negative (TN): {trueNegatives}")
print(f"False Positive (FP): {falsePositives}")
print(f"False Negative (FN): {falseNegatives}")
print(f"True Positive (TP): {truePositives}")

# Heat map (Figure 6.1): rows = actual class, columns = predicted class
display = ConfusionMatrixDisplay(
    confusionMatrix, display_labels=["Stayed", "Churned"]
)
display.plot(cmap="Blues", values_format="d")
display.ax_.set_xlabel("Predicted class")
display.ax_.set_ylabel("Actual class")
display.ax_.set_title("Confusion Matrix (Churn-Like Data)")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=200)
# Output:
# True Negative (TN): 424
# False Positive (FP): 14
# False Negative (FN): 24
# True Positive (TP): 38
