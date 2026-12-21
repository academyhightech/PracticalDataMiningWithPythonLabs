"""End-to-end preprocessing mini application for the Telco churn dataset."""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


class ChurnPreprocessor:
    """Class that combines missing-data handling, outlier treatment,
    scaling, and encoding in one place."""

    def __init__(self, numeric_columns, categorical_columns):
        # Numeric and categorical column names are stored separately
        self.numeric_columns = numeric_columns
        self.categorical_columns = categorical_columns
        self.pipeline = None
        self.outlier_bounds = {}

    def compute_outlier_bounds(self, train_data):
        # IQR-based lower/upper bounds for each numeric column are learned
        # from the training data
        for column in self.numeric_columns:
            Q1 = train_data[column].quantile(0.25)
            Q3 = train_data[column].quantile(0.75)
            iqr = Q3 - Q1
            self.outlier_bounds[column] = (
                Q1 - 1.5 * iqr,
                Q3 + 1.5 * iqr,
            )

    def clip_outliers(self, data):
        # Clipping is applied with the learned bounds; no rows are dropped
        data_copy = data.copy()
        for column, (lower, upper) in self.outlier_bounds.items():
            data_copy[column] = data_copy[column].clip(
                lower=lower, upper=upper
            )
        return data_copy

    def build_pipeline(self):
        # Numeric and categorical sub-pipelines are combined in a
        # ColumnTransformer
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        categorical_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent"),
                ),
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore"),
                ),
            ]
        )
        self.pipeline = ColumnTransformer(
            transformers=[
                (
                    "numeric",
                    numeric_pipeline,
                    self.numeric_columns,
                ),
                (
                    "categorical",
                    categorical_pipeline,
                    self.categorical_columns,
                ),
            ]
        )

    def fit_and_transform(self, train_data):
        # Outlier bounds are learned first; clipping and pipeline fitting
        # are then applied together
        self.compute_outlier_bounds(train_data)
        train_clipped = self.clip_outliers(train_data)
        self.build_pipeline()
        return self.pipeline.fit_transform(train_clipped)

    def transform(self, new_data):
        # On production/test data, ONLY the learned bounds and
        # pipeline are applied
        new_data_clipped = self.clip_outliers(new_data)
        return self.pipeline.transform(new_data_clipped)


def main():
    # Sample churn dataset containing missing values and outliers
    churn_data = pd.DataFrame(
        {
            "monthly_charges": [
                29.85,
                56.95,
                np.nan,
                42.30,
                38.50,
                480.00,
                45.00,
                60.20,
                33.10,
                70.00,
            ],
            "tenure": [1, 34, 2, 45, 8, 60, np.nan, 12, 5, 50],
            "contract": [
                "Month-to-month",
                "One year",
                "Month-to-month",
                np.nan,
                "Two year",
                "Month-to-month",
                "Month-to-month",
                "One year",
                "Month-to-month",
                "Two year",
            ],
            "churn": [1, 0, 1, 0, 0, 1, 1, 0, 1, 0],
        }
    )

    features = churn_data.drop(columns=["churn"])
    target = churn_data["churn"]

    # The train-test split comes first, using stratify to preserve the
    # churn rate
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.3,
        random_state=42,
        stratify=target,
    )

    preprocessor = ChurnPreprocessor(
        numeric_columns=["monthly_charges", "tenure"],
        categorical_columns=["contract"],
    )

    train_transformed = preprocessor.fit_and_transform(X_train)
    test_transformed = preprocessor.transform(X_test)

    print(
        "Training data model-ready shape:",
        train_transformed.shape,
    )
    print("Test data model-ready shape:", test_transformed.shape)
    print("Learned outlier bounds:")
    for column, (
        lower,
        upper,
    ) in preprocessor.outlier_bounds.items():
        print(
            f"  {column:<15} lower = {lower:7.2f}   upper = {upper:7.2f}"
        )

    # A category unseen in training leaves all one-hot columns at zero
    # in the test set
    encoder = preprocessor.pipeline.named_transformers_[
        "categorical"
    ]["encoder"]
    print(
        "Categories learned in training:",
        list(encoder.categories_[0]),
    )
    print(
        "Contract types in the test set:",
        list(X_test["contract"]),
    )
    print("One-hot columns of the test set:")
    print(test_transformed[:, 2:])


if __name__ == "__main__":
    main()
