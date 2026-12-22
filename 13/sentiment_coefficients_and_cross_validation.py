# File: sentiment_coefficients_and_cross_validation.py
from sklearn.model_selection import LeaveOneOut, StratifiedKFold, cross_val_score

# This block continues sentiment_analysis_pipeline.py and reuses its trained pipeline.
# The import also runs that script and prints its output first.
from sentiment_analysis_pipeline import (
    sentiment_pipeline, sentiment_labels, test_reviews, reviews,
)
vectorizer = sentiment_pipeline.named_steps["tfidf"]
classifier = sentiment_pipeline.named_steps["classifier"]
terms = vectorizer.get_feature_names_out()
coefficients = classifier.coef_[0]

# 1) Coefficients: terms with equal coefficients are listed alphabetically.
negative = sorted(zip(coefficients.round(6), terms))[:3]
positive = sorted(zip(-coefficients.round(6), terms))[:3]
print("Most negative:", ", ".join(f"{t} ({c:+.3f})" for c, t in negative))
print("Most positive:", ", ".join(f"{t} ({-c:+.3f})" for c, t in positive))
print(f"Intercept: {classifier.intercept_[0]:+.3f}")

# 2) How many tokens of the test reviews are in the training vocabulary?
analyzer = vectorizer.build_analyzer()
for review in test_reviews:
    tokens = analyzer(review)
    known = [t for t in tokens if t in vectorizer.vocabulary_]
    print(f"{len(known)}/{len(tokens)} in vocabulary: {known}")

# 3) Cross-validation on all 8 reviews (refit in every fold).
stratified = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
cv_scores = cross_val_score(sentiment_pipeline, reviews, sentiment_labels, cv=stratified)
print("4-fold accuracies:", cv_scores.round(3).tolist())
print(f"Mean: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
leave_one_out = cross_val_score(
    sentiment_pipeline, reviews, sentiment_labels, cv=LeaveOneOut()
)
print(f"Leave-one-out accuracy: {leave_one_out.mean():.3f}")
