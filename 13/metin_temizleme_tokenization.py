import re

# The raw customer review contains Turkish characters.
# The cleaning step aims to preserve meaningful words.
# The function will be reused in later examples.
def metni_temizle_ve_tokenlara_ayir(ham_metin: str) -> list[str]:
    kucuk_metin = ham_metin.replace("İ", "i").replace("I", "ı").lower()
    temiz_metin = re.sub(r"[^a-zçğıöşü\s]", " ", kucuk_metin)
    token_listesi = [kelime for kelime in temiz_metin.split() if len(kelime) > 1]
    return token_listesi

musteri_yorumu = "İnternetim 3 gündür çok yavaş; destek ekibi dönüş yapmadı!"
token_listesi = metni_temizle_ve_tokenlara_ayir(musteri_yorumu)

print(token_listesi)
# Output: ['internetim', 'gündür', 'çok', 'yavaş', 'destek', 'ekibi', 'dönüş', 'yapmadı']
