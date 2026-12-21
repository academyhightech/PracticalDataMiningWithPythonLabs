# performans_karsilastirmasi.py — Block 7: Apriori and FP-Growth running time
import time

from mlxtend.frequent_patterns import apriori, fpgrowth

from market_basket_onehot import islemMatrisi

def sureOlc(fonksiyon, *argumanlar, **anahtarKelimeArgumanlar):
    # Small helper that measures a function's running time in seconds.
    baslangicZamani = time.perf_counter()
    sonuc = fonksiyon(*argumanlar, **anahtarKelimeArgumanlar)
    bitisZamani = time.perf_counter()
    return sonuc, bitisZamani - baslangicZamani

# The same data and threshold are used; the average time over repeated runs is taken.
tekrarSayisi = 50
aprioriToplamSure = 0.0
fpGrowthToplamSure = 0.0

for _ in range(tekrarSayisi):
    _, gecenApriori = sureOlc(
        apriori, islemMatrisi, min_support=0.15, use_colnames=True
    )
    _, gecenFpGrowth = sureOlc(
        fpgrowth, islemMatrisi, min_support=0.15, use_colnames=True
    )
    aprioriToplamSure += gecenApriori
    fpGrowthToplamSure += gecenFpGrowth

print(f"Apriori average time: {aprioriToplamSure / tekrarSayisi * 1000:.3f} ms")
print(f"FP-Growth average time: {fpGrowthToplamSure / tekrarSayisi * 1000:.3f} ms")
# Output (example; absolute times vary by hardware):
# Apriori average time: 0.759 ms
# FP-Growth average time: 0.451 ms
