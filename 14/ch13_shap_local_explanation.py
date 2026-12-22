# File: ch13_shap_local_explanation.py
# The churn prediction for a single customer is explained with SHAP contributions.
# Positive values represent contributions that increase the churn probability.

import pandas as pd
import shap

from ch13_black_box_model import black_box_model, test_features

explainer_model = shap.Explainer(black_box_model)
explanation = explainer_model(test_features)[:, :, 1]

customer_explanation = explanation[0]  # first customer in the test set (row 301)
selected_probability = black_box_model.predict_proba(test_features.iloc[[0]])[0, 1]

contribution_table = pd.DataFrame({
    "feature": test_features.columns,
    "value": customer_explanation.data,
    "shap_contribution": customer_explanation.values
}).sort_values("shap_contribution", ascending=False)

base_value = customer_explanation.base_values
contribution_sum = customer_explanation.values.sum()
print(f"Churn probability: {selected_probability:.4f}")
print(contribution_table.to_string(index=False))
print(f"Base value + contributions: {base_value:.4f} + {contribution_sum:.4f}"
      f" = {base_value + contribution_sum:.4f}")

force_plot = shap.plots.force(customer_explanation)
shap.save_html("ch13_shap_force_plot.html", force_plot)
