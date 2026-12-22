# File: telco_churn_segmentation.py
# Purpose: Customer segmentation on Telco Churn data with K-Means + Silhouette
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

def find_dataset(file_name: str, max_depth_to_search: int = 6) -> Path:
    candidate_dir = Path.cwd()
    for _ in range(max_depth_to_search):
        candidate_path = candidate_dir / "datasets" / file_name
        if candidate_path.exists():
            return candidate_path
        candidate_dir = candidate_dir.parent
    raise FileNotFoundError(f"'{file_name}' was not found under datasets/.")

# The data is read from the supplied file datasets/telco_churn_synthetic.csv.
telcoData = pd.read_csv(find_dataset("telco_churn_synthetic.csv"))

# Select numeric and categorical features for clustering (Churn is not used for clustering)
numericColumns = ["tenure", "MonthlyCharges", "TotalCharges"]
categoricalColumns = ["Contract", "InternetService"]

# Safety step: in the original Telco data, TotalCharges may contain blank text;
# rows that cannot be converted to numbers are dropped (this synthetic data has no missing values)
telcoData["TotalCharges"] = pd.to_numeric(
    telcoData["TotalCharges"], errors="coerce"
)
cleanData = telcoData.dropna(subset=numericColumns)

# Build the preprocessing pipeline: numeric scaling + categorical one-hot encoding
preprocessingPipeline = ColumnTransformer([
    ("numeric_data", StandardScaler(), numericColumns),
    ("categorical_data", OneHotEncoder(handle_unknown="ignore"), categoricalColumns),
])
processedMatrix = preprocessingPipeline.fit_transform(cleanData)
print("Processed matrix shape:", processedMatrix.shape)

# Compare segment counts for k=2..6 using the silhouette score
silhouetteResults = {}
for k_value in range(2, 7):
    model = KMeans(n_clusters=k_value, n_init=10, random_state=42)
    labels = model.fit_predict(processedMatrix)
    silhouetteResults[k_value] = round(
        float(silhouette_score(processedMatrix, labels)), 4)
print("k -> silhouette:", silhouetteResults)

bestK = max(silhouetteResults, key=silhouetteResults.get)
print(f"Selected segment count: {bestK}, "
      f"silhouette score: {silhouetteResults[bestK]:.4f}")

# Train the final model and add the segment labels to the data
finalModel = KMeans(n_clusters=bestK, n_init=10, random_state=42)
cleanData = cleanData.copy()
cleanData["segment"] = finalModel.fit_predict(processedMatrix)

# Summarize the segment profiles (Churn is used only for interpretation afterward)
segmentSummary = cleanData.groupby("segment").agg(
    customerCount=("tenure", "size"),
    averageTenure=("tenure", "mean"),
    averageMonthlyCharge=("MonthlyCharges", "mean"),
    churnRate=("Churn", lambda x: (x == "Yes").mean()),
)
print(segmentSummary.round(3))
# Output: Processed matrix shape: (2000, 9)
# Output: k -> silhouette: {2: 0.2797, 3: 0.2661, 4: 0.2256, 5: 0.1996, 6: 0.1993}
# Output: Selected segment count: 2, silhouette score: 0.2797
