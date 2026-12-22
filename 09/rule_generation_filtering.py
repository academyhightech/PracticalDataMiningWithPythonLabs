# rule_generation_filtering.py — Block 6: Rule generation and filtering by lift
from mlxtend.frequent_patterns import association_rules, fpgrowth

from market_basket_onehot import transaction_matrix

frequentItemsets = fpgrowth(transaction_matrix, min_support=0.2, use_colnames=True)

# min_threshold is interpreted according to the metric parameter; here it is a confidence threshold.
rules_frame = association_rules(frequentItemsets, metric="confidence", min_threshold=0.5)
print(f"Total number of rules generated: {len(rules_frame)}")

# Keep only rules whose lift exceeds the 1.1 threshold (the threshold is a convention,
# not a significance test); when lift is equal, the higher-confidence rule comes first.
meaningfulRules = rules_frame[rules_frame["lift"] > 1.1].sort_values(
    ["lift", "confidence"], ascending=False
)
print(f"Number of rules with lift > 1.1: {len(meaningfulRules)}")

# We convert the frozenset columns to readable, stable text.
table = meaningfulRules[["support", "confidence", "lift"]].round(3)
table.insert(0, "consequent_items", meaningfulRules["consequents"].map(sorted).map(", ".join))
table.insert(0, "antecedent_items", meaningfulRules["antecedents"].map(sorted).map(", ".join))
print(table.head(5).to_string(index=False))
# Output:
# Total number of rules generated: 13
# Number of rules with lift > 1.1: 9
#          antecedent_items    consequent_items  support  confidence  lift
# bread, eggs      milk    0.278       1.000 1.500
#         cheese  eggs    0.222       0.800 1.440
#       butter    bread    0.333       0.857 1.403
#          bread butter    0.333       0.545 1.403
#        eggs      milk    0.500       0.900 1.350
