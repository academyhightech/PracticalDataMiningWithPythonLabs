# File: fairness_analysis.py
from collections import defaultdict

# Each record contains a prediction, the true label, and a group.
# Positive decision: prediction = 1 (customer receives the retention offer).
# Groups are visited in sorted order; output appears in the same order on every run.

def safe_ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None

def generate_fairness_report(records) -> None:
    group_summaries = defaultdict(
        lambda: {"total": 0, "positive": 0, "error": 0,
                 "actual_positive": 0, "true_positive": 0}
    )

    for record in records:
        summary = group_summaries[record["group"]]
        summary["total"] += 1
        summary["positive"] += int(record["prediction"] == 1)
        summary["error"] += int(record["prediction"] != record["actual"])
        if record["actual"] == 1:
            summary["actual_positive"] += 1
            summary["true_positive"] += int(record["prediction"] == 1)

    rates = {}
    for group in sorted(group_summaries):
        summary = group_summaries[group]
        positive_rate = safe_ratio(summary["positive"], summary["total"])
        true_positive_rate = safe_ratio(summary["true_positive"], summary["actual_positive"])
        error_rate = safe_ratio(summary["error"], summary["total"])
        rates[group] = (positive_rate, true_positive_rate)
        tpr = "undefined" if true_positive_rate is None else f"{true_positive_rate:.2f}"
        print(f"{group}: positive={positive_rate:.2f}, TPR={tpr}, error={error_rate:.2f}")

    delta_dp = rates["A"][0] - rates["B"][0]
    a, b = rates["A"][1], rates["B"][1]
    gap = "undefined" if a is None or b is None else f"{a - b:.2f}"
    print(f"Demographic parity difference (A - B): {delta_dp:.2f}")
    print(f"Equal opportunity difference (A - B): {gap}")

sample_records = [
    {"group": "A", "prediction": 1, "actual": 1},
    {"group": "A", "prediction": 1, "actual": 0},
    {"group": "A", "prediction": 0, "actual": 0},
    {"group": "B", "prediction": 1, "actual": 1},
    {"group": "B", "prediction": 0, "actual": 0},
    {"group": "B", "prediction": 0, "actual": 0},
]
generate_fairness_report(sample_records)
