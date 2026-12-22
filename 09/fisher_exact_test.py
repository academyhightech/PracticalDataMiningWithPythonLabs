# fisher_exact_test.py — Testing the chance probability of a rule with Fisher's exact test
from scipy.stats import fisher_exact
from market_basket_onehot import transaction_matrix

def contingencyTable(antecedent_items, consequent_items):
    # Rows: X present / absent; columns: Y present / absent.
    x = transaction_matrix[antecedent_items].all(axis=1)
    y = transaction_matrix[consequent_items].all(axis=1)
    return [[int((x & y).sum()), int((x & ~y).sum())],
            [int((~x & y).sum()), int((~x & ~y).sum())]]

for antecedent_items, consequent_items in [(["bread", "eggs"], ["milk"]), (["eggs"], ["milk"])]:
    table = contingencyTable(antecedent_items, consequent_items)
    # One-sided test: is co-occurrence more frequent than expected under independence?
    _, pValue = fisher_exact(table, alternative="greater")
    print(f"{', '.join(antecedent_items)} -> {', '.join(consequent_items)}: table={table}, p={pValue:.3f}")
# Output:
# bread, eggs -> milk: table=[[5, 0], [7, 6]], p=0.092
# eggs -> milk: table=[[9, 1], [3, 5]], p=0.032
