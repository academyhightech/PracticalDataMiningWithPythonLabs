# destek_guven_lift.py — Block 3: Support, confidence, and lift functions with
# manual verification
from market_basket_islem_verisi import islemListesi

def destekHesapla(ogeKumesi, islemler):
    # Returns the proportion of transactions that contain the entire given itemset.
    icerenIslemSayisi = sum(1 for islem in islemler if set(ogeKumesi).issubset(islem))
    return icerenIslemSayisi / len(islemler)

def guvenHesapla(oncul, sonuc, islemler):
    # Confidence of X -> Y: support(X union Y) / support(X)
    birlesikKume = set(oncul) | set(sonuc)
    return destekHesapla(birlesikKume, islemler) / destekHesapla(oncul, islemler)

def liftHesapla(oncul, sonuc, islemler):
    # The actual co-occurrence ratio compared with the expected value if X and Y were independent.
    birlesikKume = set(oncul) | set(sonuc)
    return destekHesapla(birlesikKume, islemler) / (
        destekHesapla(oncul, islemler) * destekHesapla(sonuc, islemler)
    )

# Two-direction rule comparison: ekmek->sut and sut->ekmek will have the same
# support but different confidence values.
ekmekDestegi = destekHesapla(["ekmek"], islemListesi)
sutDestegi = destekHesapla(["sut"], islemListesi)
ekmekSutBirlikteDestek = destekHesapla(["ekmek", "sut"], islemListesi)

guvenEkmekSut = guvenHesapla(["ekmek"], ["sut"], islemListesi)
guvenSutEkmek = guvenHesapla(["sut"], ["ekmek"], islemListesi)
liftDegeri = liftHesapla(["ekmek"], ["sut"], islemListesi)

print(f"Support(ekmek): {ekmekDestegi:.3f}")
print(f"Support(sut): {sutDestegi:.3f}")
print(f"Support(ekmek, sut): {ekmekSutBirlikteDestek:.3f}")
print(f"Confidence(ekmek -> sut): {guvenEkmekSut:.3f}")
print(f"Confidence(sut -> ekmek): {guvenSutEkmek:.3f}")
print(f"Lift(ekmek -> sut): {liftDegeri:.3f}")
# Output:
# Support(ekmek): 0.611
# Support(sut): 0.667
# Support(ekmek, sut): 0.389
# Confidence(ekmek -> sut): 0.636
# Confidence(sut -> ekmek): 0.583
# Lift(ekmek -> sut): 0.955
