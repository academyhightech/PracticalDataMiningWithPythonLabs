import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

# The texts match the cleaning logic used in the earlier examples.
# CountVectorizer shows raw frequencies; TfidfVectorizer shows weights.
# The same document order is kept in both tables.
temiz_yorumlar = [
    "internet yavaş destek yetersiz",
    "fatura yüksek destek iyi",
    "internet hızlı bağlantı iyi",
]

sayim_vektorlestirici = CountVectorizer()
tfidf_vektorlestirici = TfidfVectorizer()

sayim_matrisi = sayim_vektorlestirici.fit_transform(temiz_yorumlar)
tfidf_matrisi = tfidf_vektorlestirici.fit_transform(temiz_yorumlar)

sayim_tablosu = pd.DataFrame(
    sayim_matrisi.toarray(),
    columns=sayim_vektorlestirici.get_feature_names_out(),
)
tfidf_tablosu = pd.DataFrame(
    tfidf_matrisi.toarray().round(2),
    columns=tfidf_vektorlestirici.get_feature_names_out(),
)

print("Bag-of-Words:")
print(sayim_tablosu)
print("\nTF-IDF:")
print(tfidf_tablosu)
