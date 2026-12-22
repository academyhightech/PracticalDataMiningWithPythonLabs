# File: ChapterMiniApp.py
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import Pipeline

class CustomerReviewAnalyzer:
    # The class keeps the training data and the prediction pipeline together.
    # This simple example does not replace production-scale data governance.
    # Every new review goes through the same transformation chain.
    def __init__(self) -> None:
        self.train_reviews = [
            "internet fast support helpful",
            "bill high connection constantly dropping",
            "app useful service good",
            "technician visit problem unresolved",
        ]
        self.labels = [1, 0, 1, 0]
        self.pipeline = Pipeline(
            [
                ("tfidf", TfidfVectorizer()),
                ("classifier", LogisticRegression(max_iter=1000)),
            ]
        )

    def train(self) -> None:
        # Training learns the TF-IDF vocabulary and the classifier weights.
        # This method must be called before any new predictions.
        # The small dataset is for illustration only.
        self.pipeline.fit(self.train_reviews, self.labels)

    def analyze(self, new_review: str, uncertainty_margin: float = 0.05) -> None:
        # Empty inputs produce an explanatory warning instead of a model prediction.
        # If p(positive) is within the uncertainty margin of 0.5, no decision is made.
        # All training reviews with an equal similarity score are reported.
        if not new_review.strip():
            print("Warning: empty review cannot be analyzed.")
            return

        p_positive = self.pipeline.predict_proba([new_review])[0, 1]
        if abs(p_positive - 0.5) < uncertainty_margin:
            sentiment = "uncertain (human review required)"
        else:
            sentiment = "positive" if p_positive > 0.5 else "negative"

        vectorizer = self.pipeline.named_steps["tfidf"]
        train_matrix = vectorizer.transform(self.train_reviews)
        new_vector = vectorizer.transform([new_review])
        similarity_scores = cosine_similarity(new_vector, train_matrix).flatten()
        highest = similarity_scores.max()

        print(f"Review: {new_review}")
        print(f"Sentiment prediction: {sentiment}, p(positive) = {p_positive:.3f}")
        print(f"Highest similarity: {highest:.2f}")
        for index in np.flatnonzero(np.isclose(similarity_scores, highest)):
            label = "positive" if self.labels[index] == 1 else "negative"
            print(f"  - {self.train_reviews[index]} ({label})")

if __name__ == "__main__":
    # The main flow creates the class, trains it, and analyzes two new reviews.
    # In a real project, the data should be read from a secure source.
    analyzer = CustomerReviewAnalyzer()
    analyzer.train()
    analyzer.analyze("internet slow and support team left problem unresolved")
    analyzer.analyze("bill high and connection constantly dropping")
