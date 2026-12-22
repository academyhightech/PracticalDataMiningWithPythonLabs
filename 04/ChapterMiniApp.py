# ChapterMiniApp.py
# Combines feature engineering, PCA, feature selection, and t-SNE in one pipeline
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.manifold import TSNE

class FeaturePipeline:
    # Produces model-ready and visualization-ready output from raw Telco Churn data

    def __init__(self, variance_threshold=0.90, selected_feature_count=6):
        self.scaler = StandardScaler()
        self.pca_model = PCA(n_components=variance_threshold, random_state=42)
        self.feature_selector = SelectKBest(
            score_func=f_classif, k=selected_feature_count
        )

    def derive_features(self, data_frame, reference_date):
        # Derives tenure and ratio features from the raw columns
        data_frame = data_frame.copy()
        data_frame["tenure_months"] = (
            (reference_date - data_frame["contract_start"]).dt.days // 30
        )
        total = data_frame["total_charge"]
        data_frame["charge_ratio"] = data_frame["monthly_charge"] / total.mask(total == 0)
        return data_frame.drop(columns=["contract_start"])

    def fit_transform_train(self, training_data, training_target, reference_date):
        # All transformations are learned from the training data only
        derived_train = self.derive_features(training_data, reference_date)
        numeric_columns = derived_train.drop(columns=["customer_id"])

        self.training_medians = numeric_columns.median()
        numeric_columns = numeric_columns.fillna(self.training_medians)
        scaled_train = self.scaler.fit_transform(numeric_columns)
        selected_train = self.feature_selector.fit_transform(scaled_train, training_target)
        train_pca = self.pca_model.fit_transform(selected_train)
        return train_pca

    def transform_test(self, test_data, reference_date):
        # Only the learned transformations are applied to the test data (transform)
        derived_test = self.derive_features(test_data, reference_date)
        numeric_columns = derived_test.drop(columns=["customer_id"])

        numeric_columns = numeric_columns.fillna(self.training_medians)
        scaled_test = self.scaler.transform(numeric_columns)
        selected_test = self.feature_selector.transform(scaled_test)
        test_pca = self.pca_model.transform(selected_test)
        return test_pca

    def project_for_display(self, full_data, reference_date):
        # t-SNE is for visualization only; no training/test split is made
        derived = self.derive_features(full_data, reference_date)
        numeric_columns = derived.drop(columns=["customer_id"])
        clean = numeric_columns.fillna(numeric_columns.median())
        scaled = StandardScaler().fit_transform(clean)
        return TSNE(
            n_components=2, perplexity=10, random_state=42
        ).fit_transform(scaled)

def main():
    # Generating synthetic training and test customer data
    rng = np.random.default_rng(21)
    reference_date = pd.Timestamp("2024-06-01")

    def generate_data(n):
        return pd.DataFrame({
            "customer_id": [f"M{i:03d}" for i in range(n)],
            "contract_start": pd.to_datetime("2022-01-01") +
                pd.to_timedelta(rng.integers(0, 880, n), unit="D"),
            "monthly_charge": rng.normal(70, 20, n),
            "total_charge": rng.normal(2000, 800, n).clip(min=0),
            "service_count": rng.integers(1, 9, n),
            "support_ticket_count": rng.integers(0, 10, n),
            "payment_delay": rng.integers(0, 5, n),
        })

    training_data = generate_data(300)
    test_data = generate_data(100)
    training_target = (training_data["support_ticket_count"] > 6).astype(int)

    pipeline = FeaturePipeline()
    train_result = pipeline.fit_transform_train(training_data, training_target, reference_date)
    test_result = pipeline.transform_test(test_data, reference_date)

    print("Training PCA output shape:", train_result.shape)
    print("Test PCA output shape:", test_result.shape)
    # Output:
    # Training PCA output shape: (300, 6)
    # Test PCA output shape: (100, 6)

if __name__ == "__main__":
    main()
