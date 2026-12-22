# File: ChapterMiniApp.py
from dataclasses import dataclass
from statistics import mean
from datetime import datetime, timezone

# The application uses only the required customer fields.
# Every prediction is recorded together with the model version.
# Drift and fairness results are reported for human review.

@dataclass
class Customer:
    customer_code: str
    monthly_charge: float
    group: str

class ChurnMonitoringSystem:
    def __init__(self, model_version: str, drift_threshold: float):
        self.model_version = model_version
        self.drift_threshold = drift_threshold
        self.prediction_log = []

    def add_prediction(self, customer: Customer, probability: float, actual: int) -> None:
        # Decision threshold: 0.20, selected in Appendix A using out-of-fold (OOF) training probabilities.
        prediction = int(probability >= 0.20)
        self.prediction_log.append({
            "prediction_id": len(self.prediction_log) + 1,  # Unique within this run
            "model_version": self.model_version,
            "probability": probability,
            "group": customer.group,
            "prediction": prediction,
            "actual": actual,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
        print(f"{customer.customer_code}: prediction={prediction}, "
              f"version={self.model_version}")

    def check_drift(self, reference_charges, current_charges) -> bool:
        difference = abs(mean(reference_charges) - mean(current_charges))
        print(f"Drift gap: {difference:.2f}")
        return difference > self.drift_threshold

    def check_fairness(self) -> None:
        # Groups are derived from the records and sorted; because set order can change
        # from run to run, the output order is fixed with sorted().
        for group in sorted({k["group"] for k in self.prediction_log}):
            group_records = [k for k in self.prediction_log if k["group"] == group]
            error = sum(k["prediction"] != k["actual"] for k in group_records)
            positive = sum(k["prediction"] == 1 for k in group_records)
            print(
                f"Group {group}: positive={positive / len(group_records):.2f}, "
                f"error={error / len(group_records):.2f}"
            )

def main() -> None:
    system = ChurnMonitoringSystem("churn-logreg-1.2.0", drift_threshold=8.0)
    system.add_prediction(Customer("M-1042", 79.9, "A"), 0.78, 1)
    system.add_prediction(Customer("M-2077", 54.0, "B"), 0.12, 0)

    drift_detected = system.check_drift([45, 51, 54], [65, 71, 78])
    system.check_fairness()

    if drift_detected:
        print("Decision: Model sent for human review.")
    else:
        print("Decision: Monitoring continues.")

    # Output: Drift gap: 21.33
    # Output: Decision: Model sent for human review.

if __name__ == "__main__":
    main()
