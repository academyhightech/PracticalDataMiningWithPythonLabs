# File: cosine_similarity_search.py
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# The first review is treated like a search query.
# The other reviews are compared to find similar complaints.
# The scores will be sorted from highest to lowest.
reviews = [
    "internet connection constantly dropping",
    "internet not connecting very slow",
    "bill higher than expected",
]

vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(reviews)
similarity_scores = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix).flatten()

ranked_results = sorted(
    enumerate(similarity_scores),
    key=lambda result: result[1],
    reverse=True,
)

for review_index, similarity_score in ranked_results:
    print(f"{similarity_score:.2f} -> {reviews[review_index]}")
