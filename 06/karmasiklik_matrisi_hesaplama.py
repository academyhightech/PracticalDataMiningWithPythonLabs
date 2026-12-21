# karmasiklik_matrisi_hesaplama.py
# Compute and interpret a confusion matrix on synthetic churn-like data

from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib
matplotlib.use("Agg")  # draws to a PNG file without opening a window
import matplotlib.pyplot as plt

# Generate imbalanced synthetic data resembling churn (12% churn rate)
churnOzellikler, churnEtiketler = make_classification(
    n_samples=2000, n_features=8, weights=[0.88, 0.12], random_state=42
)

# Train/test split
xEgitim, xTest, yEgitim, yTest = train_test_split(
    churnOzellikler, churnEtiketler, test_size=0.25, stratify=churnEtiketler,
    random_state=42
)

# Logistic regression model from Chapter 5
model = LogisticRegression(max_iter=500)
model.fit(xEgitim, yEgitim)
tahminEtiketleri = model.predict(xTest)

# Compute the confusion matrix: rows=actual, columns=predicted
karmasiklikMatrisi = confusion_matrix(yTest, tahminEtiketleri)
gercekNegatif, yanlisPozitif, yanlisNegatif, gercekPozitif = karmasiklikMatrisi.ravel()

print(f"True Negative (TN): {gercekNegatif}")
print(f"False Positive (FP): {yanlisPozitif}")
print(f"False Negative (FN): {yanlisNegatif}")
print(f"True Positive (TP): {gercekPozitif}")

# Heat map (Figure 6.1): rows = actual class, columns = predicted class
gosterim = ConfusionMatrixDisplay(
    karmasiklikMatrisi, display_labels=["Kalan", "Ayrılan"]
)
gosterim.plot(cmap="Blues", values_format="d")
gosterim.ax_.set_xlabel("Predicted class")
gosterim.ax_.set_ylabel("Actual class")
gosterim.ax_.set_title("Confusion Matrix (Churn-Like Data)")
plt.tight_layout()
plt.savefig("karmasiklik_matrisi.png", dpi=200)
# Output:
# True Negative (TN): 424
# False Positive (FP): 14
# False Negative (FN): 24
# True Positive (TP): 38
