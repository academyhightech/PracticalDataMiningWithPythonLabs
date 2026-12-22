# File: ch13_shap_lime_comparison.py
# The most influential feature from SHAP and LIME is compared for each test customer.
# Disagreeing customers are listed for human review.

import numpy as np
import shap
from lime.lime_tabular import LimeTabularExplainer

from ch13_black_box_model import (
    churn_probabilities, training_features, black_box_model,
    test_features
)

feature_names = test_features.columns.tolist()
shap_explanation = shap.Explainer(black_box_model)(test_features)[:, :, 1]

def lime_explanation(row):
    """Generates a new LIME explanation for each customer with the same seed (42)."""
    explainer_model = LimeTabularExplainer(
        training_features.values, feature_names=feature_names,
        mode="classification", random_state=42
    )
    return explainer_model.explain_instance(
        row, churn_probabilities, num_features=3
    )

disagreements = []
for index in range(len(test_features)):
    shap_values = shap_explanation.values[index]
    shap_top_feature = int(np.argmax(np.abs(shap_values)))
    lime = lime_explanation(test_features.iloc[index].values)
    lime_coefficients = dict(lime.as_map()[1])
    lime_top_feature = max(lime_coefficients, key=lambda j: abs(lime_coefficients[j]))
    if shap_top_feature != lime_top_feature:
        disagreements.append((index, shap_values, lime, lime_coefficients))

print(f"Most influential feature differs: {len(disagreements)} / {len(test_features)}")
first_rows = [int(test_features.index[s]) for s, *_ in disagreements[:8]]
print("First 8 disagreeing data rows:", first_rows)

# Example: data row 77 (test position 12)
index, shap_values, lime, lime_coefficients = next(
    u for u in disagreements if test_features.index[u[0]] == 77
)
p = black_box_model.predict_proba(test_features.iloc[[index]])[0, 1]
print(f"\nCustomer 77: model p = {p:.3f}, LIME surrogate prediction = "
      f"{lime.local_pred[0]:.3f}")
for j, name in enumerate(feature_names):
    print(f"{name:<15} SHAP {shap_values[j]:+.3f}   LIME {lime_coefficients[j]:+.3f}")
for rule, weight in lime.as_list():
    print(f"LIME rule: {rule}: {weight:+.3f}")
