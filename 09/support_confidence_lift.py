# support_confidence_lift.py — Block 3: Support, confidence, and lift functions with
# manual verification
from market_basket_transactions import transactions_list

def computeSupport(itemset, transactions):
    # Returns the proportion of transactions that contain the entire given itemset.
    containingCount = sum(1 for transaction in transactions if set(itemset).issubset(transaction))
    return containingCount / len(transactions)

def computeConfidence(antecedent_items, consequent_items, transactions):
    # Confidence of X -> Y: support(X union Y) / support(X)
    unionSet = set(antecedent_items) | set(consequent_items)
    return computeSupport(unionSet, transactions) / computeSupport(antecedent_items, transactions)

def computeLift(antecedent_items, consequent_items, transactions):
    # The actual co-occurrence ratio compared with the expected value if X and Y were independent.
    unionSet = set(antecedent_items) | set(consequent_items)
    return computeSupport(unionSet, transactions) / (
        computeSupport(antecedent_items, transactions) * computeSupport(consequent_items, transactions)
    )

# Two-direction rule comparison: bread->milk and milk->bread will have the same
# support but different confidence values.
breadSupport = computeSupport(["bread"], transactions_list)
milkSupport = computeSupport(["milk"], transactions_list)
breadMilkSupport = computeSupport(["bread", "milk"], transactions_list)

confidenceBreadMilk = computeConfidence(["bread"], ["milk"], transactions_list)
confidenceMilkBread = computeConfidence(["milk"], ["bread"], transactions_list)
liftValue = computeLift(["bread"], ["milk"], transactions_list)

print(f"Support(bread): {breadSupport:.3f}")
print(f"Support(milk): {milkSupport:.3f}")
print(f"Support(bread, milk): {breadMilkSupport:.3f}")
print(f"Confidence(bread -> milk): {confidenceBreadMilk:.3f}")
print(f"Confidence(milk -> bread): {confidenceMilkBread:.3f}")
print(f"Lift(bread -> milk): {liftValue:.3f}")
# Output:
# Support(bread): 0.611
# Support(milk): 0.667
# Support(bread, milk): 0.389
# Confidence(bread -> milk): 0.636
# Confidence(milk -> bread): 0.583
# Lift(bread -> milk): 0.955
