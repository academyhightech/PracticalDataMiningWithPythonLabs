# fisher_kesin_testi.py — Testing the chance probability of a rule with Fisher's exact test
from scipy.stats import fisher_exact
from market_basket_onehot import islemMatrisi

def dortluTablo(oncul, sonuc):
    # Rows: X present / absent; columns: Y present / absent.
    x = islemMatrisi[oncul].all(axis=1)
    y = islemMatrisi[sonuc].all(axis=1)
    return [[int((x & y).sum()), int((x & ~y).sum())],
            [int((~x & y).sum()), int((~x & ~y).sum())]]

for oncul, sonuc in [(["ekmek", "yumurta"], ["sut"]), (["yumurta"], ["sut"])]:
    tablo = dortluTablo(oncul, sonuc)
    # One-sided test: is co-occurrence more frequent than expected under independence?
    _, pDegeri = fisher_exact(tablo, alternative="greater")
    print(f"{', '.join(oncul)} -> {', '.join(sonuc)}: table={tablo}, p={pDegeri:.3f}")
# Output:
# ekmek, yumurta -> sut: table=[[5, 0], [7, 6]], p=0.092
# yumurta -> sut: table=[[9, 1], [3, 5]], p=0.032
