from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# The first review is treated like a search query.
# The other reviews are compared to find similar complaints.
# The scores will be sorted from highest to lowest.
yorumlar = [
    "internet bağlantısı sürekli kopuyor",
    "bağlantı kesiliyor internet çok yavaş",
    "fatura tutarım beklediğimden yüksek",
]

vektorlestirici = TfidfVectorizer()
tfidf_matrisi = vektorlestirici.fit_transform(yorumlar)
benzerlik_skorlari = cosine_similarity(tfidf_matrisi[0:1], tfidf_matrisi).flatten()

sirali_sonuclar = sorted(
    enumerate(benzerlik_skorlari),
    key=lambda sonuc: sonuc[1],
    reverse=True,
)

for yorum_indeksi, benzerlik_skoru in sirali_sonuclar:
    print(f"{benzerlik_skoru:.2f} -> {yorumlar[yorum_indeksi]}")
