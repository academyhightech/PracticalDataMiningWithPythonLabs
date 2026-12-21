import numpy as np
from collections import Counter

# Fix the random generator so that the results are reproducible
rng = np.random.default_rng(seed=42)

# 10 customer IDs (0-9) representing the original dataset
musteriKimlikleri = np.arange(10)
print("Original dataset:", musteriKimlikleri)

# Bootstrap sample: with replacement (replace=True), same size as the original
bootstrapOrnegi = rng.choice(
    musteriKimlikleri, size=len(musteriKimlikleri), replace=True
)
print("Bootstrap sample :", bootstrapOrnegi)

# Count how many times each observation repeats, using Counter
tekrarSayaci = Counter(bootstrapOrnegi)
tekrarlar = {int(k): v for k, v in sorted(tekrarSayaci.items())}
print("Repeat counts   :", tekrarlar)

# OOB (Out-of-Bag) observations: IDs that never appear in the bootstrap sample
oobGozlemler = set(musteriKimlikleri) - set(bootstrapOrnegi)
print("OOB (left out)  :", sorted(int(k) for k in oobGozlemler))
print(f"OOB rate: {len(oobGozlemler) / len(musteriKimlikleri):.1%}")

# Output:
# Original dataset: [0 1 2 3 4 5 6 7 8 9]
# Bootstrap sample : [0 7 6 4 4 8 0 6 2 0]
# Repeat counts   : {0: 3, 2: 1, 4: 2, 6: 2, 7: 1, 8: 1}
# OOB (left out)  : [1, 3, 5, 9]
# OOB rate: 40.0%
