# File: ch13_mini_app.py
# A standalone mini application that explains churn predictions with SHAP and LIME.
# The data is generated with the same settings as the chapter's shared data.

import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

FEATURE_NAMES = ["tenure", "MonthlyCharges", "TotalCharges"]

class ChurnExplanationApp:
    def __init__(self, random_state=42, recommendation_threshold=0.60):
        self.random_state = random_state
        self.recommendation_threshold = recommendation_threshold
        self.model = RandomForestClassifier(
            n_estimators=200, random_state=random_state
        )

    def prepare_data(self):
        # Synthetic data; the scaling is identical to the chapter's first code block.
        feature_matrix, target_array = make_classification(
            n_samples=400, n_features=3, n_informative=3, n_redundant=0,
            n_clusters_per_class=1, weights=[0.75, 0.25],
            random_state=self.random_state
        )
        features = pd.DataFrame(feature_matrix, columns=FEATURE_NAMES)
        features["tenure"] = (
            features["tenure"] * 12 + 36
        ).clip(1, 72).round(0)
        features["MonthlyCharges"] = (
            features["MonthlyCharges"] * 15 + 65
        ).clip(18, 120).round(2)
        features["TotalCharges"] = (
            features["TotalCharges"] * 500 + 2000
        ).clip(0, None).round(2)
        return features, pd.Series(target_array, name="Churn")

    def probabilities(self, array):
        return self.model.predict_proba(pd.DataFrame(array, columns=FEATURE_NAMES))

    def run_analysis(self, test_index=0):
        features, target = self.prepare_data()
        train_x, test_x, train_y, _ = train_test_split(
            features, target, test_size=0.25, stratify=target,
            random_state=self.random_state
        )
        self.model.fit(train_x, train_y)

        selected_customer = test_x.iloc[[test_index]]
        churn_probability = self.model.predict_proba(selected_customer)[0, 1]

        shap_explanation = shap.Explainer(self.model)(selected_customer)[0, :, 1]
        shap_table = pd.DataFrame({
            "feature": FEATURE_NAMES,
            "value": shap_explanation.data,
            "SHAP contribution": shap_explanation.values.round(3)
        }).sort_values("SHAP contribution", ascending=False)

        lime_explainer = LimeTabularExplainer(
            training_data=train_x.values,
            feature_names=FEATURE_NAMES,
            class_names=["Stayed", "Churned"],
            mode="classification",
            random_state=self.random_state
        )
        lime_result = lime_explainer.explain_instance(
            selected_customer.iloc[0].values, self.probabilities, num_features=3
        )

        print(f"--- Churn XAI report: data row {selected_customer.index[0]} ---")
        print(f"Churn probability: {churn_probability:.1%}")
        print(f"SHAP base value: {shap_explanation.base_values:.3f}")
        print("\nSHAP contributions:")
        print(shap_table.to_string(index=False))
        print("\nLIME explanation:")
        for rule, weight in lime_result.as_list():
            print(f"- {rule}: {weight:.3f}")

        if churn_probability >= self.recommendation_threshold:
            print("\nRecommendation: A personalized retention offer "
                  "should be prepared for the customer.")
        else:
            print("\nRecommendation: The customer should be kept on the "
                  "routine monitoring list.")

def main():
    try:
        ChurnExplanationApp().run_analysis()
    except ValueError as error:
        print(f"Data processing error: {error}")

if __name__ == "__main__":
    main()
