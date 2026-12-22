# File: clustering_analysis_miniapp.py
# Purpose: combine the clustering techniques learned in this chapter in a single application
import json

import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score

def cluster_distribution(labels):
    # Convert numpy integers to Python int so the dictionary can be written to JSON
    return {int(k): int((labels == k).sum()) for k in sorted(set(labels))}

class ClusteringAnalysisApp:
    """Compares three different clustering approaches on customer data."""

    def __init__(self, dataFrame, numericColumns):
        self.data_frame = dataFrame
        self.numericColumns = numericColumns
        self.scaled_data = None

    def preprocess(self):
        # Standardize the numeric columns and prepare them for clustering
        scaler = StandardScaler()
        self.scaled_data = scaler.fit_transform(
            self.data_frame[self.numericColumns]
        )
        return self.scaled_data

    def find_best_k(self, kRange=range(2, 7)):
        # Compare candidate k values by silhouette score
        results = {}
        for k_value in kRange:
            model = KMeans(n_clusters=k_value, n_init=10, random_state=42)
            labels = model.fit_predict(self.scaled_data)
            score = silhouette_score(self.scaled_data, labels)
            results[k_value] = round(float(score), 4)
        return max(results, key=results.get), results

    def apply_kmeans(self, k_value):
        model = KMeans(n_clusters=k_value, n_init=10, random_state=42)
        return model.fit_predict(self.scaled_data)

    def apply_hierarchical(self, k_value):
        model = AgglomerativeClustering(n_clusters=k_value, linkage="ward")
        return model.fit_predict(self.scaled_data)

    def apply_dbscan(self, epsValue=0.5, minSamples=3):
        # min_samples counts the point itself; in groups of 3-4 people,
        # min_samples=5 leaves no core points and every point becomes noise
        model = DBSCAN(eps=epsValue, min_samples=minSamples)
        return model.fit_predict(self.scaled_data)

    def generate_report(self):
        # Run all three methods and return a comparative summary
        bestK, silhouetteResults = self.find_best_k()
        dbscanLabels = self.apply_dbscan()
        return {
            "suggested_k": bestK,
            "silhouette_scores": silhouetteResults,
            "kmeans_cluster_distribution": cluster_distribution(self.apply_kmeans(bestK)),
            "hierarchical_cluster_distribution": cluster_distribution(self.apply_hierarchical(bestK)),
            "dbscan_cluster_distribution": cluster_distribution(dbscanLabels),
            "dbscan_noise_count": int((dbscanLabels == -1).sum()),
        }

def main():
    # Create sample customer data (in a real project, use pd.read_csv)
    sampleData = pd.DataFrame({
        "monthly_spending": [20, 25, 22, 80, 85, 78, 150, 155, 148, 30],
        "service_count": [1, 2, 1, 5, 6, 5, 9, 10, 9, 2],
    })

    app = ClusteringAnalysisApp(sampleData, ["monthly_spending", "service_count"])
    app.preprocess()
    report = app.generate_report()

    print("=== Clustering Analysis Report ===")
    print(f"Suggested k: {report['suggested_k']}")
    print(f"Silhouette scores: {report['silhouette_scores']}")
    print(f"K-Means distribution: {report['kmeans_cluster_distribution']}")
    print(f"Hierarchical distribution: {report['hierarchical_cluster_distribution']}")
    print(f"DBSCAN distribution: {report['dbscan_cluster_distribution']}")
    print(f"DBSCAN noise count: {report['dbscan_noise_count']}")
    noiseCount5 = int((app.apply_dbscan(minSamples=5) == -1).sum())
    print(f"DBSCAN noise count with min_samples=5: {noiseCount5}")
    print("JSON:", json.dumps(report["kmeans_cluster_distribution"]))

if __name__ == "__main__":
    main()
