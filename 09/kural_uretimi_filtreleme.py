# kural_uretimi_filtreleme.py — Block 6: Rule generation and filtering by lift
from mlxtend.frequent_patterns import association_rules, fpgrowth

from market_basket_onehot import islemMatrisi

sikKumeler = fpgrowth(islemMatrisi, min_support=0.2, use_colnames=True)

# min_threshold is interpreted according to the metric parameter; here it is a confidence threshold.
kurallar = association_rules(sikKumeler, metric="confidence", min_threshold=0.5)
print(f"Total number of rules generated: {len(kurallar)}")

# Keep only rules whose lift exceeds the 1.1 threshold (the threshold is a convention,
# not a significance test); when lift is equal, the higher-confidence rule comes first.
anlamliKurallar = kurallar[kurallar["lift"] > 1.1].sort_values(
    ["lift", "confidence"], ascending=False
)
print(f"Number of rules with lift > 1.1: {len(anlamliKurallar)}")

# We convert the frozenset columns to readable, stable text.
tablo = anlamliKurallar[["support", "confidence", "lift"]].round(3)
tablo.insert(0, "sonuc", anlamliKurallar["consequents"].map(sorted).map(", ".join))
tablo.insert(0, "oncul", anlamliKurallar["antecedents"].map(sorted).map(", ".join))
print(tablo.head(5).to_string(index=False))
# Output:
# Total number of rules generated: 13
# Number of rules with lift > 1.1: 9
#          oncul    sonuc  support  confidence  lift
# ekmek, yumurta      sut    0.278       1.000 1.500
#         peynir  yumurta    0.222       0.800 1.440
#       tereyagi    ekmek    0.333       0.857 1.403
#          ekmek tereyagi    0.333       0.545 1.403
#        yumurta      sut    0.500       0.900 1.350
