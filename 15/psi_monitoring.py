# File: psi_monitoring.py
import math

import numpy as np

# Production rule of the animation page: 250 customers per month, with the mean
# fluctuating seasonally around 65 and a standard deviation of 15. In the
# "spread-only" scenario, the standard deviation rises to 30 after month 15,
# while the mean stays the same.
PER_MONTH = 250
EPS = 0.0001  # small value used in place of q in an empty bin

def monthly_charges(month: int, z: np.ndarray, spread: float) -> np.ndarray:
    mean = 65 + 2.5 * math.sin(2 * math.pi * (month - 1) / 12)
    return np.round(np.clip(mean + spread * z, 18, 120), 2)

def bin_counts(values: np.ndarray, boundaries: np.ndarray) -> np.ndarray:
    return np.bincount(np.searchsorted(boundaries, values, side="right"), minlength=10)

def psi_term(p: float, q: float) -> float:
    q = q if q > 0 else EPS  # ln(q / p) is undefined when q = 0
    return (q - p) * math.log(q / p)

rng = np.random.default_rng(2)  # same seed as the page's data
z_values = []
for _ in range(18):
    z_values.append(rng.standard_normal(PER_MONTH))
    rng.random(PER_MONTH)  # the page draws these for labels; not used here

reference = np.concatenate([monthly_charges(month, z_values[month - 1], 15.0)
                            for month in range(1, 7)])
current = monthly_charges(18, z_values[17], 30.0)  # month 18, double the spread

print(f"Mean difference: {abs(current.mean() - reference.mean()):.2f}")
print(f"Std: {reference.std(ddof=1):.2f} -> {current.std(ddof=1):.2f}")

# Bins: deciles of the reference (9 inner boundaries, both outer ends open).
boundaries = np.percentile(reference, [10, 20, 30, 40, 50, 60, 70, 80, 90])
p_shares = bin_counts(reference, boundaries) / len(reference)
q_shares = bin_counts(current, boundaries) / len(current)

total = 0.0
for i, (p, q) in enumerate(zip(p_shares, q_shares), start=1):
    term = psi_term(p, q)
    total += term
    print(f"Bin {i:2d}: p={p:.3f}  q={q:.3f}  term={term:.3f}")
print(f"PSI = {total:.3f}")
print(f"Term of the empty bin alone (p=0.1, q=0): {psi_term(0.1, 0.0):.3f}")
