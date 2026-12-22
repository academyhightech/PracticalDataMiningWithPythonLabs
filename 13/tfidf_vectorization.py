# File: tfidf_vectorization.py
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

# The texts are already lowercase and free of punctuation.
# CountVectorizer shows raw frequencies; TfidfVectorizer shows weights.
# The same document order is kept in both tables.
clean_reviews = [
    "internet slow support inadequate",
    "bill high support good",
    "internet fast connection good",
]

count_vectorizer = CountVectorizer()
tfidf_vectorizer = TfidfVectorizer()

count_matrix = count_vectorizer.fit_transform(clean_reviews)
tfidf_matrix = tfidf_vectorizer.fit_transform(clean_reviews)

count_table = pd.DataFrame(
    count_matrix.toarray(),
    columns=count_vectorizer.get_feature_names_out(),
)
tfidf_table = pd.DataFrame(
    tfidf_matrix.toarray().round(2),
    columns=tfidf_vectorizer.get_feature_names_out(),
)

print("Bag-of-Words:")
print(count_table.to_string())
print("\nTF-IDF:")
print(tfidf_table.to_string())
