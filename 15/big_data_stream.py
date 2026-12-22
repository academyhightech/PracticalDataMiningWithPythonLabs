# File: big_data_stream.py
import csv
import random
from collections import Counter
from pathlib import Path

# Records are read one at a time instead of loading the large file at once.
# The counter tracks the distribution of churn status.
# Malformed rows do not stop the entire process.
# In production, this file comes from an external source; here a small
# sample file is generated synthetically to demonstrate the streaming logic.

def create_sample_file(file_path: Path, record_count: int = 500) -> None:
    rng = random.Random(42)
    with file_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["CustomerCode", "Churn"])
        writer.writeheader()
        for i in range(record_count):
            status = "Yes" if rng.random() < 0.27 else "No"
            writer.writerow({"CustomerCode": f"M-{i:04d}", "Churn": status})
        # A short row with a missing field, as may occur in real data, is appended.
        file.write("M-INVALID\n")

def read_records(file_path: Path):
    with file_path.open("r", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            yield row

def summarize(file_path: Path) -> None:
    churn_counter = Counter()
    total_records = 0
    skipped_records = 0

    for record in read_records(file_path):
        # For a short row, DictReader sets the missing field to None; no KeyError is raised.
        churn_status = (record.get("Churn") or "").strip()
        if not churn_status:
            skipped_records += 1
            continue
        churn_counter[churn_status] += 1
        total_records += 1

    print(f"Processed records: {total_records}")
    print(f"Skipped records: {skipped_records}")
    print(f"Churn distribution: {dict(churn_counter)}")

if __name__ == "__main__":
    sample_file = Path("telco_churn_sample.csv")
    create_sample_file(sample_file)
    summarize(sample_file)
