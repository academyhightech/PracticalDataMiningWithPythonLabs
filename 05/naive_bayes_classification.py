import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

np.random.seed(23)
sample_count = 220
contract_months = np.random.randint(1, 60, sample_count)
complaint_count = np.random.randint(0, 6, sample_count)
churn_label = (
    (contract_months < 15).astype(int) + (complaint_count >= 3).astype(int) >= 1
).astype(int)
feature_matrix = np.column_stack([contract_months, complaint_count]).astype(float)

X_train, X_test, y_train, y_test = train_test_split(
    feature_matrix, churn_label, test_size=0.3, random_state=23
)

# GaussianNB assumes a normal distribution within each class for numeric features
naive_bayes_model = GaussianNB()
naive_bayes_model.fit(X_train, y_train)

predictions = naive_bayes_model.predict(X_test)
accuracy_value = accuracy_score(y_test, predictions)

# We examine the class prior and posterior probabilities for the first test sample
first_sample = X_test[0:1]
posterior_probabilities = naive_bayes_model.predict_proba(first_sample)

class_priors = naive_bayes_model.class_prior_.round(3)
print(f"Test accuracy: {accuracy_value:.3f}")
print(f"Class prior probabilities (stayed, churned): {class_priors}")
print(f"First sample: {first_sample[0]} (contract duration, complaint count)")
print(f"Posterior for the first sample (stayed, churned): {posterior_probabilities[0].round(3)}")
# Output: Test accuracy: 0.909
# Output: Class prior probabilities (stayed, churned): [0.383 0.617]
# Output: First sample: [18.  1.] (contract duration, complaint count)
# Output: Posterior for the first sample (stayed, churned): [0.815 0.185]
