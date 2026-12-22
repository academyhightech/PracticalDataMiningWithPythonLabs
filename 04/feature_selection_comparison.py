import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif, RFE
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Synthetic churn dataset: 8 features, binary target variable
rng = np.random.default_rng(3)
sample_count = 400
feature_frame = pd.DataFrame({
    "monthly_charge": rng.normal(70, 20, sample_count),
    "total_charge": rng.normal(2000, 800, sample_count),
    "service_count": rng.integers(1, 9, sample_count),
    "tenure_months": rng.integers(1, 60, sample_count),
    "constant_value": np.ones(sample_count),  # zero variance, carries no information
    "noise_feature": rng.normal(0, 1, sample_count),  # pure noise
    "support_ticket_count": rng.integers(0, 10, sample_count),
    "payment_delay": rng.integers(0, 5, sample_count),
})
# Target variable is constructed to relate to tenure and support requests
churn_target = (
    (feature_frame["tenure_months"] < 12).astype(int)
    | (feature_frame["support_ticket_count"] > 6).astype(int)
)

# 1) Filter method - Variance threshold: removes constant/near-constant columns
variance_filter = VarianceThreshold(threshold=0.01)
variance_filter.fit(feature_frame)
retained_columns = feature_frame.columns[variance_filter.get_support()]
removed_columns = feature_frame.columns[~variance_filter.get_support()]
print("Columns removed by variance threshold:", list(removed_columns))
# The next steps work with the table after the constant column is removed
filtered_frame = feature_frame[retained_columns]

# 2) Filter method - F-score: each column's individual relationship with the target
f_scores, _ = f_classif(filtered_frame, churn_target)
score_table = pd.Series(f_scores, index=filtered_frame.columns)
print("F-scores (highest to lowest):")
print(score_table.sort_values(ascending=False).round(2).to_string())

# There is a large gap between the first two scores and the third: k = 2
selection_count = 2
selector = SelectKBest(score_func=f_classif, k=selection_count)
selector.fit(filtered_frame, churn_target)
k_best_columns = filtered_frame.columns[selector.get_support()]
print("Columns selected by SelectKBest:", list(k_best_columns))

# 3) Wrapper method - RFE: scaling and logistic regression in the same Pipeline
rfe_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("rfe", RFE(
        estimator=LogisticRegression(max_iter=1000),
        n_features_to_select=selection_count,
    )),
])
rfe_pipeline.fit(filtered_frame, churn_target)
rfe_selector = rfe_pipeline.named_steps["rfe"]
rfe_columns = filtered_frame.columns[rfe_selector.get_support()]
print("Columns selected by RFE:", list(rfe_columns))

# RFE ranking: 1 = selected; the larger the number, the earlier the column was eliminated
rfe_ranking = pd.Series(rfe_selector.ranking_, index=filtered_frame.columns)
print("RFE ranking:")
print(rfe_ranking.sort_values().to_string())
