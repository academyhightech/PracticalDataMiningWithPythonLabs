# apriori_frequent_itemsets.py — Block 4: Frequent itemset extraction with Apriori
from mlxtend.frequent_patterns import apriori

# The one-hot matrix from Block 2 is imported from the file in the same folder.
from market_basket_onehot import transaction_matrix

# As min_support decreases, more itemsets meet the threshold (become frequent).
for thresholdValue in (0.5, 0.3, 0.15):
    frequentItemsetsApriori = apriori(
        transaction_matrix, min_support=thresholdValue, use_colnames=True
    )
    print(f"min_support={thresholdValue} -> {len(frequentItemsetsApriori)} frequent itemsets")
# Output:
# min_support=0.5 -> 4 frequent itemsets
# min_support=0.3 -> 7 frequent itemsets
# min_support=0.15 -> 16 frequent itemsets

frequentItemsetsApriori = apriori(transaction_matrix, min_support=0.3, use_colnames=True)
# The print order of items inside a frozenset can change between runs;
# for stable output, we convert the items to an alphabetical text.
displayTable = frequentItemsetsApriori.assign(
    itemsets=frequentItemsetsApriori["itemsets"].map(sorted).map(", ".join)
)
print(displayTable.sort_values("support", ascending=False).head(5).round(3))
# Output (first 5 rows, support in descending order):
#    support    itemsets
# 3    0.667        milk
# 0    0.611       bread
# 2    0.556        eggs
# 6    0.500  eggs, milk
# 1    0.389      butter
