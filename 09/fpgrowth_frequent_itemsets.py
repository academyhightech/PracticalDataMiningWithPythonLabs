# fpgrowth_frequent_itemsets.py — Block 5: Frequent itemset extraction with FP-Growth
from mlxtend.frequent_patterns import apriori, fpgrowth

from market_basket_onehot import transaction_matrix

frequentItemsetsApriori = apriori(transaction_matrix, min_support=0.3, use_colnames=True)
frequentItemsetsFpGrowth = fpgrowth(transaction_matrix, min_support=0.3, use_colnames=True)

# At the same threshold, Apriori and FP-Growth should produce the same number of itemsets;
# the difference between them is only the computation method, not the result set.
print(f"Apriori itemset count: {len(frequentItemsetsApriori)}")
print(f"FP-Growth itemset count: {len(frequentItemsetsFpGrowth)}")
# Output:
# Apriori itemset count: 7
# FP-Growth itemset count: 7

aprioriItemsets = set(frozenset(k) for k in frequentItemsetsApriori["itemsets"])
fpGrowthItemsets = set(frozenset(k) for k in frequentItemsetsFpGrowth["itemsets"])
print(f"Did the two methods find the same itemsets? {aprioriItemsets == fpGrowthItemsets}")
# Output: Did the two methods find the same itemsets? True
