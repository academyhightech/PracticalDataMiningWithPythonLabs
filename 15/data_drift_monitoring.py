# File: data_drift_monitoring.py
from statistics import mean

# Represents the training data from the reference period.
# Represents new production records from the current period.
# Only inputs are monitored: this is a data (input) drift check.
# If the threshold is exceeded, a human review is triggered.

def mean_difference(reference_values, current_values) -> float:
    return abs(mean(reference_values) - mean(current_values))

def generate_drift_report(reference_values, current_values, threshold: float) -> None:
    difference = mean_difference(reference_values, current_values)
    status = "WARNING" if difference > threshold else "NORMAL"

    print(f"Reference mean: {mean(reference_values):.2f}")
    print(f"Current mean: {mean(current_values):.2f}")
    print(f"Drift difference: {difference:.2f} | Status: {status}")
    if status == "WARNING":
        print("Human review is required.")

reference_monthly_charges = [45, 51, 54, 62, 67]
current_monthly_charges = [58, 64, 71, 76, 82]
generate_drift_report(reference_monthly_charges, current_monthly_charges, threshold=8.0)
