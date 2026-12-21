# pazar_sepeti_analiz_miniapp.py — End-to-end application combining the chapter's concepts
import time

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder

class PazarSepetiAnalizcisi:
    # Takes transaction data, compares two algorithms, and finds the most meaningful rule.

    def __init__(self, islemListesi, minimumDestek=0.2, minimumGuven=0.5):
        self.islemListesi = islemListesi
        self.minimumDestek = minimumDestek
        self.minimumGuven = minimumGuven
        self.islemMatrisi = None

    def matrisiHazirla(self):
        # Converts the raw transaction list into a one-hot encoded matrix.
        kodlayici = TransactionEncoder()
        kodlanmisDizi = kodlayici.fit(self.islemListesi).transform(self.islemListesi)
        self.islemMatrisi = pd.DataFrame(kodlanmisDizi, columns=kodlayici.columns_)
        return self.islemMatrisi

    def algoritmalariKarsilastir(self):
        # Reports the run time and result equality of Apriori and FP-Growth.
        baslangic = time.perf_counter()
        aprioriSonuc = apriori(
            self.islemMatrisi, min_support=self.minimumDestek, use_colnames=True
        )
        aprioriSuresi = time.perf_counter() - baslangic

        baslangic = time.perf_counter()
        fpGrowthSonuc = fpgrowth(
            self.islemMatrisi, min_support=self.minimumDestek, use_colnames=True
        )
        fpGrowthSuresi = time.perf_counter() - baslangic

        aprioriKumeleri = set(frozenset(k) for k in aprioriSonuc["itemsets"])
        fpGrowthKumeleri = set(frozenset(k) for k in fpGrowthSonuc["itemsets"])

        return {
            "apriori_suresi": aprioriSuresi,
            "fp_growth_suresi": fpGrowthSuresi,
            "sonuclar_esit_mi": aprioriKumeleri == fpGrowthKumeleri,
            "sik_kumeler": fpGrowthSonuc,
        }

    def enAnlamliKuraliBul(self, sikKumeler):
        # Among rules that pass the confidence threshold, selects the one with the highest lift;
        # on a tie in lift, the rule with higher confidence comes first.
        kurallar = association_rules(
            sikKumeler, metric="confidence", min_threshold=self.minimumGuven
        )
        anlamliKurallar = kurallar[kurallar["lift"] > 1.0]
        if anlamliKurallar.empty:
            return None
        return anlamliKurallar.sort_values(
            ["lift", "confidence"], ascending=False
        ).iloc[0]

def main():
    # Synthetic 18-receipt market basket data from the chapter (same as Block 1).
    islemListesi = [
        ["ekmek", "sut", "yumurta"],
        ["ekmek", "tereyagi"],
        ["sut", "yumurta", "peynir"],
        ["ekmek", "sut", "tereyagi", "yumurta"],
        ["peynir", "yumurta"],
        ["ekmek", "sut"],
        ["ekmek", "tereyagi", "recel"],
        ["sut", "yumurta"],
        ["ekmek", "sut", "yumurta", "peynir"],
        ["tereyagi", "recel"],
        ["ekmek", "tereyagi", "sut"],
        ["yumurta", "peynir", "sut"],
        ["ekmek", "sut", "yumurta"],
        ["ekmek", "recel"],
        ["sut", "peynir"],
        ["ekmek", "sut", "yumurta", "tereyagi"],
        ["yumurta", "sut"],
        ["ekmek", "tereyagi"],
    ]

    analizci = PazarSepetiAnalizcisi(islemListesi, minimumDestek=0.2, minimumGuven=0.5)
    analizci.matrisiHazirla()
    karsilastirmaSonucu = analizci.algoritmalariKarsilastir()

    print(f"Apriori time: {karsilastirmaSonucu['apriori_suresi'] * 1000:.3f} ms")
    print(f"FP-Growth time: {karsilastirmaSonucu['fp_growth_suresi'] * 1000:.3f} ms")
    print(f"Results equal?: {karsilastirmaSonucu['sonuclar_esit_mi']}")

    enAnlamliKural = analizci.enAnlamliKuraliBul(karsilastirmaSonucu["sik_kumeler"])
    if enAnlamliKural is not None:
        # frozenset items are printed in alphabetical order for stable output.
        oncul = ", ".join(sorted(enAnlamliKural["antecedents"]))
        sonuc = ", ".join(sorted(enAnlamliKural["consequents"]))
        print(
            f"Most meaningful rule: {oncul} -> {sonuc} "
            f"(confidence={enAnlamliKural['confidence']:.3f}, "
            f"lift={enAnlamliKural['lift']:.3f})"
        )

if __name__ == "__main__":
    main()
# Output (sample; times vary by hardware):
# Apriori time: 1.650 ms
# FP-Growth time: 0.649 ms
# Results equal?: True
# Most meaningful rule: ekmek, yumurta -> sut (confidence=1.000, lift=1.500)
