# File: data_science_readiness.py
import sys
import pandas as pd

# The small dataset represents the Telco Churn context.
customer_data = {
    "customer_id": [101, 102, 103],
    "monthly_charge": [79.90, 55.50, 102.30],
    "churned": [0, 1, 0],
}
# The dictionary is converted into a data frame for table operations.
customer_frame = pd.DataFrame(customer_data)
# The interpreter path is reported to verify the environment's isolation.
interpreter_path = sys.executable

print(f"Active interpreter: {interpreter_path}")
print("\nCustomer table:")
print(customer_frame)
print(f"\nAverage monthly fee: {customer_frame['monthly_charge'].mean():.2f}")

if customer_frame["churned"].isin([0, 1]).all():
    print("Target variable check passed.")
else:
    print("Unexpected value found in the target variable.")

if ".venv" in interpreter_path.lower():
    print("Virtual environment marker found.")
else:
    print("Check the interpreter path in the project settings.")
