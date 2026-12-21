# apriori_sik_kumeler.py — Block 4: Frequent itemset extraction with Apriori
from mlxtend.frequent_patterns import apriori

# The one-hot matrix from Block 2 is imported from the file in the same folder.
from market_basket_onehot import islemMatrisi

# As min_support decreases, more itemsets meet the threshold (become frequent).
for esikDegeri in (0.5, 0.3, 0.15):
    sikKumelerApriori = apriori(
        islemMatrisi, min_support=esikDegeri, use_colnames=True
    )
    print(f"min_support={esikDegeri} -> {len(sikKumelerApriori)} frequent itemsets")
# Output:
# min_support=0.5 -> 4 frequent itemsets
# min_support=0.3 -> 7 frequent itemsets
# min_support=0.15 -> 16 frequent itemsets

sikKumelerApriori = apriori(islemMatrisi, min_support=0.3, use_colnames=True)
# The print order of items inside a frozenset can change between runs;
# for stable output, we convert the items to an alphabetical text.
gosterim = sikKumelerApriori.assign(
    itemsets=sikKumelerApriori["itemsets"].map(sorted).map(", ".join)
)
print(gosterim.sort_values("support", ascending=False).head(5).round(3))
# Output (first 5 rows, support in descending order):
#    support      itemsets
# 1    0.667           sut
# 0    0.611         ekmek
# 3    0.556       yumurta
# 6    0.500  sut, yumurta
# 2    0.389      tereyagi
