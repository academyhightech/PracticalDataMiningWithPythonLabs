# File: ch13_lime_mechanism.py
# Shows LIME's bins, proximity weights and seed stability.

import numpy as np
from lime.lime_tabular import LimeTabularExplainer

from ch13_black_box_model import (
    churn_probabilities, training_features, test_features
)

# 1) Bins: each feature is split into four bins based on the training-data quartiles.
quartiles = np.percentile(training_features, [25, 50, 75], axis=0)
for index, feature_name in enumerate(training_features.columns):
    boundaries = " / ".join(f"{c:.2f}" for c in quartiles[:, index])
    print(f"{feature_name}: quartile boundaries {boundaries}")

# 2) Proximity: d = √(count of features whose bin differs from the customer's)
width = 0.75 * np.sqrt(3)
print(f"Kernel width: {width:.3f}")
for differing in range(4):
    d = np.sqrt(differing)
    print(f"{differing} differing bin(s): d = {d:.3f}, "
          f"weight = {np.sqrt(np.exp(-d**2 / width**2)):.3f}")

# 3) Stability: range of the tenure coefficient across 11 seeds
customer = test_features.iloc[0].values
for sample_count in [5000, 50]:
    coefficients = []
    for seed in [42, *range(10)]:
        explainer_model = LimeTabularExplainer(
            training_features.values,
            feature_names=training_features.columns.tolist(),
            mode="classification", random_state=seed
        )
        explanation = explainer_model.explain_instance(
            customer, churn_probabilities,
            num_features=3, num_samples=sample_count
        )
        coefficients.append(dict(explanation.as_map()[1])[0])  # 0 = tenure
    print(f"{sample_count} samples: tenure coefficient "
          f"{min(coefficients):.3f} – {max(coefficients):.3f}")
