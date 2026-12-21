from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# This small dataset is prepared for teaching purposes only.
# Labels: positive=1, negative=0.
# In real use, labeling rules should be documented separately.
yorumlar = [
    "internet çok hızlı ve destek ekibi ilgili",
    "fatura beklediğimden yüksek müşteri hizmetleri kötü",
    "bağlantı sürekli kopuyor çözüm bulunamadı",
    "uygulama kolay kullanılıyor hizmetten memnunum",
    "modem arızalı destek kaydıma dönüş yapılmadı",
    "paketim uygun fiyatlı internet kalitesi iyi",
    "taahhüt koşulları açık ve işlem hızlı",
    "çekim gücü düşük sürekli sorun yaşıyorum",
]

duygu_etiketleri = [1, 0, 0, 1, 0, 1, 1, 0]

egitim_yorumlari, test_yorumlari, egitim_etiketleri, test_etiketleri = train_test_split(
    yorumlar,
    duygu_etiketleri,
    test_size=0.25,
    random_state=42,
    stratify=duygu_etiketleri,
)

duygu_boru_hatti = Pipeline(
    steps=[
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        ("siniflandirici", LogisticRegression(max_iter=1000)),
    ]
)

try:
    duygu_boru_hatti.fit(egitim_yorumlari, egitim_etiketleri)
    tahminler = duygu_boru_hatti.predict(test_yorumlari)

    print(classification_report(test_etiketleri, tahminler, zero_division=0))
    yeni_yorum = ["bağlantı sorunu çözüldü destek ekibi çok ilgili"]
    print("Prediction:", duygu_boru_hatti.predict(yeni_yorum)[0])
    olasilik = duygu_boru_hatti.predict_proba(yeni_yorum)[0, 1]
    print(f"p(positive) = {olasilik:.3f}")
except ValueError as hata:
    print(f"Data error: {hata}")
