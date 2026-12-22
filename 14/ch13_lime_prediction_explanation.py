# File: ch13_lime_prediction_explanation.py
# LIME builds a local surrogate model around the prediction for a single customer.
# The explanation is saved in both HTML and PNG formats.

import matplotlib.pyplot as plt
from lime.lime_tabular import LimeTabularExplainer

from ch13_black_box_model import (
    churn_probabilities, training_features, black_box_model,
    test_features
)

selected_customer = test_features.iloc[[0]]  # row 301

lime_explainer = LimeTabularExplainer(
    training_data=training_features.values,
    feature_names=training_features.columns.tolist(),
    class_names=["Stayed", "Churned"],
    mode="classification",
    random_state=42
)

lime_explanation = lime_explainer.explain_instance(
    data_row=selected_customer.iloc[0].values,
    predict_fn=churn_probabilities,
    num_features=3
)

lime_explanation.save_to_file("ch13_lime_explanation.html")

lime_figure = lime_explanation.as_pyplot_figure()
lime_figure.set_size_inches(8, 4)
plt.title("LIME: local explanation for customer 301")
plt.xlabel("Surrogate model coefficient (churn class)")
plt.tight_layout()
plt.savefig("ch13_lime_explanation.png", dpi=200)
plt.close()

for rule, weight in lime_explanation.as_list():
    print(f"{rule}: {weight:.3f}")

model_probability = black_box_model.predict_proba(selected_customer)[0, 1]
print(f"Intercept: {lime_explanation.intercept[1]:.3f}")
print(f"Surrogate prediction: {lime_explanation.local_pred[0]:.3f}"
      f" (model: {model_probability:.3f})")
print(f"Local fit (weighted R²): {lime_explanation.score:.3f}")
