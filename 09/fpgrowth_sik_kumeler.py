# fpgrowth_sik_kumeler.py — Block 5: Frequent itemset extraction with FP-Growth
from mlxtend.frequent_patterns import apriori, fpgrowth

from market_basket_onehot import islemMatrisi

sikKumelerApriori = apriori(islemMatrisi, min_support=0.3, use_colnames=True)
sikKumelerFpGrowth = fpgrowth(islemMatrisi, min_support=0.3, use_colnames=True)

# At the same threshold, Apriori and FP-Growth should produce the same number of itemsets;
# the difference between them is only the computation method, not the result set.
print(f"Apriori itemset count: {len(sikKumelerApriori)}")
print(f"FP-Growth itemset count: {len(sikKumelerFpGrowth)}")
# Output:
# Apriori itemset count: 7
# FP-Growth itemset count: 7

aprioriKumeleri = set(frozenset(k) for k in sikKumelerApriori["itemsets"])
fpGrowthKumeleri = set(frozenset(k) for k in sikKumelerFpGrowth["itemsets"])
print(f"Did the two methods find the same itemsets? {aprioriKumeleri == fpGrowthKumeleri}")
# Output: Did the two methods find the same itemsets? True
