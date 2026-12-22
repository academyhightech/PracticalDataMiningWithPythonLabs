# File: mlops_model_monitoring.py
import json
from datetime import datetime, timezone
from pathlib import Path

# The model version is added to every prediction record.
# Log records are kept in JSON Lines format.
# Timestamps are written in UTC.

def append_prediction_record(
    customer_id: str, probability: float, model_version: str
) -> None:
    record = {
        "customer_id": customer_id,
        "churn_probability": round(probability, 3),
        "model_version": model_version,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    log_path = Path("prediction_log.jsonl")
    with log_path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Record added: {record['model_version']}")
    print(f"Prediction log updated: {log_path.name}")

append_prediction_record("M-1042", 0.782, "churn-logreg-1.2.0")
