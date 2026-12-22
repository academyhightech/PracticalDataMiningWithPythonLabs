# File: sentiment_analysis_pipeline.py
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# This small dataset is prepared for teaching purposes only.
# Labels: positive=1, negative=0.
# In real use, labeling rules should be documented separately.
reviews = [
    "internet very fast and support team helpful",
    "bill higher than expected customer service bad",
    "connection constantly dropping no solution found",
    "app easy to use happy with service",
    "modem faulty support ticket still unanswered",
    "affordable plan with good internet quality",
    "contract terms clear and activation fast",
    "weak signal constantly having problems",
]

sentiment_labels = [1, 0, 0, 1, 0, 1, 1, 0]

train_reviews, test_reviews, train_labels, test_labels = train_test_split(
    reviews,
    sentiment_labels,
    test_size=0.25,
    random_state=42,
    stratify=sentiment_labels,
)

sentiment_pipeline = Pipeline(
    steps=[
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        ("classifier", LogisticRegression(max_iter=1000)),
    ]
)

try:
    sentiment_pipeline.fit(train_reviews, train_labels)
    predicted_labels = sentiment_pipeline.predict(test_reviews)

    print(classification_report(test_labels, predicted_labels, zero_division=0))
    new_review = ["connection problem solved support team very helpful"]
    print("Prediction:", sentiment_pipeline.predict(new_review)[0])
    probability = sentiment_pipeline.predict_proba(new_review)[0, 1]
    print(f"p(positive) = {probability:.3f}")
except ValueError as error:
    print(f"Data error: {error}")
