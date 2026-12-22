# File: ch13_shap_global_explanation.py
# SHAP examines the random forest's behavior across the entire test dataset.
# The plot shows the directional contributions of features to the prediction.

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from ch13_black_box_model import black_box_model, test_features

# shap.Explainer recognizes tree models and selects TreeExplainer.
explainer_model = shap.Explainer(black_box_model)
# Explanation object: (customer, feature, class); class 1 = churn.
explanation = explainer_model(test_features)[:, :, 1]
print(f"Explainer: {type(explainer_model).__name__}")

shap.plots.beeswarm(explanation, show=False, color_bar_label="Feature value")
color_bar = plt.gcf().axes[-1]
color_bar.set_yticklabels(["Low", "High"])
plt.title("Global SHAP summary (100 test customers)")
plt.xlabel("SHAP value (contribution to churn probability)")
plt.tight_layout()
plt.savefig("ch13_shap_global_summary.png", dpi=200)
plt.close()

mean_absolute_contribution = pd.DataFrame({
    "feature": test_features.columns,
    "mean_absolute_shap": np.abs(explanation.values).mean(axis=0)
}).sort_values("mean_absolute_shap", ascending=False)
print(mean_absolute_contribution.round(3).to_string(index=False))

# Reading the summary plot: the direction of the relationship between value and contribution
for index, feature_name in enumerate(test_features.columns):
    r = np.corrcoef(test_features[feature_name], explanation.values[:, index])[0, 1]
    print(f"{feature_name}: value–SHAP correlation {r:+.2f}")
