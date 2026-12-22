import numpy as np
import pandas as pd

# Threshold selection turns model predictions into business decisions.
# The campaign cost is calculated for each selected customer.
# The simplified revenue calculation must be validated with a real experiment.
def compute_threshold_results(
    true_labels: pd.Series,
    churn_probabilities: pd.Series,
    threshold: float,
    campaign_cost: float = 35.0,
    retention_value: float = 180.0,
) -> dict:
    selected = churn_probabilities >= threshold
    actual_churners = true_labels.astype(int) == 1
    true_positives = (selected & actual_churners).sum()

    selected_customers = int(selected.sum())
    cost = selected_customers * campaign_cost
    expected_value = true_positives * retention_value - cost

    return {
        "threshold": threshold,
        "selected_customers": selected_customers,
        "correct_selections": int(true_positives),
        "net_value": round(float(expected_value), 2),
    }

rng = np.random.default_rng(42)
n = 500
true_labels = pd.Series(rng.choice([0, 1], size=n, p=[0.73, 0.27]))
churn_probabilities = pd.Series(
    np.clip(true_labels * 0.4 + rng.random(n) * 0.6, 0, 1)
)
result = compute_threshold_results(true_labels, churn_probabilities, threshold=0.55)
print(result)
