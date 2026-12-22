# market_basket_analysis_miniapp.py — End-to-end application combining the chapter's concepts
import time

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder

class MarketBasketAnalyzer:
    # Takes transaction data, compares two algorithms, and finds the most meaningful rule.

    def __init__(self, transactions_list, minimumSupport=0.2, minimumConfidence=0.5):
        self.transactions_list = transactions_list
        self.minimumSupport = minimumSupport
        self.minimumConfidence = minimumConfidence
        self.transaction_matrix = None

    def prepareMatrix(self):
        # Converts the raw transaction list into a one-hot encoded matrix.
        encoder = TransactionEncoder()
        encodedArray = encoder.fit(self.transactions_list).transform(self.transactions_list)
        self.transaction_matrix = pd.DataFrame(encodedArray, columns=encoder.columns_)
        return self.transaction_matrix

    def compareAlgorithms(self):
        # Reports the run time and result equality of Apriori and FP-Growth.
        start = time.perf_counter()
        aprioriResult = apriori(
            self.transaction_matrix, min_support=self.minimumSupport, use_colnames=True
        )
        aprioriTime = time.perf_counter() - start

        start = time.perf_counter()
        fpGrowthResult = fpgrowth(
            self.transaction_matrix, min_support=self.minimumSupport, use_colnames=True
        )
        fpGrowthTime = time.perf_counter() - start

        aprioriItemsets = set(frozenset(k) for k in aprioriResult["itemsets"])
        fpGrowthItemsets = set(frozenset(k) for k in fpGrowthResult["itemsets"])

        return {
            "apriori_time": aprioriTime,
            "fp_growth_time": fpGrowthTime,
            "results_equal": aprioriItemsets == fpGrowthItemsets,
            "frequent_itemsets": fpGrowthResult,
        }

    def findMostMeaningfulRule(self, frequentItemsets):
        # Among rules that pass the confidence threshold, selects the one with the highest lift;
        # on a tie in lift, the rule with higher confidence comes first.
        rules_frame = association_rules(
            frequentItemsets, metric="confidence", min_threshold=self.minimumConfidence
        )
        meaningfulRules = rules_frame[rules_frame["lift"] > 1.0]
        if meaningfulRules.empty:
            return None
        return meaningfulRules.sort_values(
            ["lift", "confidence"], ascending=False
        ).iloc[0]

def main():
    # Synthetic 18-receipt market basket data from the chapter (same as Block 1).
    transactions_list = [
        ["bread", "milk", "eggs"],
        ["bread", "butter"],
        ["milk", "eggs", "cheese"],
        ["bread", "milk", "butter", "eggs"],
        ["cheese", "eggs"],
        ["bread", "milk"],
        ["bread", "butter", "jam"],
        ["milk", "eggs"],
        ["bread", "milk", "eggs", "cheese"],
        ["butter", "jam"],
        ["bread", "butter", "milk"],
        ["eggs", "cheese", "milk"],
        ["bread", "milk", "eggs"],
        ["bread", "jam"],
        ["milk", "cheese"],
        ["bread", "milk", "eggs", "butter"],
        ["eggs", "milk"],
        ["bread", "butter"],
    ]

    analyzer = MarketBasketAnalyzer(transactions_list, minimumSupport=0.2, minimumConfidence=0.5)
    analyzer.prepareMatrix()
    comparisonResult = analyzer.compareAlgorithms()

    print(f"Apriori time: {comparisonResult['apriori_time'] * 1000:.3f} ms")
    print(f"FP-Growth time: {comparisonResult['fp_growth_time'] * 1000:.3f} ms")
    print(f"Results equal?: {comparisonResult['results_equal']}")

    mostMeaningfulRule = analyzer.findMostMeaningfulRule(comparisonResult["frequent_itemsets"])
    if mostMeaningfulRule is not None:
        # frozenset items are printed in alphabetical order for stable output.
        antecedent_items = ", ".join(sorted(mostMeaningfulRule["antecedents"]))
        consequent_items = ", ".join(sorted(mostMeaningfulRule["consequents"]))
        print(
            f"Most meaningful rule: {antecedent_items} -> {consequent_items} "
            f"(confidence={mostMeaningfulRule['confidence']:.3f}, "
            f"lift={mostMeaningfulRule['lift']:.3f})"
        )

if __name__ == "__main__":
    main()
# Output (sample; times vary by hardware):
# Apriori time: 1.650 ms
# FP-Growth time: 0.649 ms
# Results equal?: True
# Most meaningful rule: bread, eggs -> milk (confidence=1.000, lift=1.500)
