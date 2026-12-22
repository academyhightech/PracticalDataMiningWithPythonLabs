# performance_comparison.py — Block 7: Apriori and FP-Growth running time
import time

from mlxtend.frequent_patterns import apriori, fpgrowth

from market_basket_onehot import transaction_matrix

def measureTime(function, *args, **kwargs):
    # Small helper that measures a function's running time in seconds.
    startTime = time.perf_counter()
    result = function(*args, **kwargs)
    endTime = time.perf_counter()
    return result, endTime - startTime

# The same data and threshold are used; the average time over repeated runs is taken.
repeatCount = 50
aprioriTotalTime = 0.0
fpGrowthTotalTime = 0.0

for _ in range(repeatCount):
    _, elapsedApriori = measureTime(
        apriori, transaction_matrix, min_support=0.15, use_colnames=True
    )
    _, elapsedFpGrowth = measureTime(
        fpgrowth, transaction_matrix, min_support=0.15, use_colnames=True
    )
    aprioriTotalTime += elapsedApriori
    fpGrowthTotalTime += elapsedFpGrowth

print(f"Apriori average time: {aprioriTotalTime / repeatCount * 1000:.3f} ms")
print(f"FP-Growth average time: {fpGrowthTotalTime / repeatCount * 1000:.3f} ms")
# Output (example; absolute times vary by hardware):
# Apriori average time: 0.759 ms
# FP-Growth average time: 0.451 ms
