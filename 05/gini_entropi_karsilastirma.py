import math

def gini_hesapla(sinif_sayilari):
    """Computes the Gini index from the class distribution in a node."""
    toplam = sum(sinif_sayilari)
    if toplam == 0:
        return 0.0
    olasiliklar = [sayi / toplam for sayi in sinif_sayilari]
    return 1 - sum(p ** 2 for p in olasiliklar)

def entropi_hesapla(sinif_sayilari):
    """Computes the entropy (in bits) from the class distribution in a node."""
    toplam = sum(sinif_sayilari)
    if toplam == 0:
        return 0.0
    olasiliklar = [sayi / toplam for sayi in sinif_sayilari if sayi > 0]
    return -sum(p * math.log2(p) for p in olasiliklar)

# Before the split: 100 customers, 40 churned (churn), 60 retained
ebeveyn_dugum = [40, 60]

# After the split, left branch: short-contract customers (mostly churned)
sol_dal = [35, 15]
# After the split, right branch: long-contract customers (mostly retained)
sag_dal = [5, 45]

gini_ebeveyn = gini_hesapla(ebeveyn_dugum)
gini_sol = gini_hesapla(sol_dal)
gini_sag = gini_hesapla(sag_dal)

entropi_ebeveyn = entropi_hesapla(ebeveyn_dugum)
entropi_sol = entropi_hesapla(sol_dal)
entropi_sag = entropi_hesapla(sag_dal)

# Post-split impurity via weighted average
toplam_sol = sum(sol_dal)
toplam_sag = sum(sag_dal)
toplam_ornek = toplam_sol + toplam_sag

gini_bolunme_sonrasi = (
    (toplam_sol / toplam_ornek) * gini_sol + (toplam_sag / toplam_ornek) * gini_sag
)
entropi_bolunme_sonrasi = (
    (toplam_sol / toplam_ornek) * entropi_sol
    + (toplam_sag / toplam_ornek) * entropi_sag
)
bilgi_kazanimi = entropi_ebeveyn - entropi_bolunme_sonrasi

print(
    f"Parent Gini: {gini_ebeveyn:.3f}, "
    f"Post-split Gini: {gini_bolunme_sonrasi:.3f}"
)
print(
    f"Parent Entropy: {entropi_ebeveyn:.3f}, "
    f"Post-split Entropy: {entropi_bolunme_sonrasi:.3f}"
)
print(f"Information gain: {bilgi_kazanimi:.3f} bit")
# Output: Parent Gini: 0.480, Post-split Gini: 0.300
# Output: Parent Entropy: 0.971, Post-split Entropy: 0.675
# Output: Information gain: 0.296 bit
