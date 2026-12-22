import pandas as pd
import numpy as np

# Creating a Telco Churn-like raw dataset sample
customer_data = pd.DataFrame({
    "customer_id": ["M001", "M002", "M003", "M004"],
    "contract_start": pd.to_datetime(
        ["2023-01-15", "2021-06-01", "2024-03-10", "2020-11-20"]
    ),
    "monthly_charge": [65.50, 89.90, 45.00, 110.25],
    "total_charge": [786.00, 3237.60, 135.00, 5731.00],
    "service_count": [3, 6, 2, 8],
})

# Reference date: the day the data was collected (analysis time)
reference_date = pd.Timestamp("2024-06-01")

# 1) Date parsing: number of months since contract start (tenure)
customer_data["tenure_months"] = (
    (reference_date - customer_data["contract_start"]).dt.days // 30
)

# 2) Ratio feature: monthly charge to total charge ratio (spending intensity)
customer_data["charge_ratio"] = (
    customer_data["monthly_charge"] / customer_data["total_charge"]
)

# 3) Interaction feature: product of number of services and monthly charge
#    (represents high-service, high-charge customers in a single column)
customer_data["service_charge_interaction"] = (
    customer_data["service_count"] * customer_data["monthly_charge"]
)

print(customer_data[[
    "customer_id", "tenure_months", "charge_ratio", "service_charge_interaction"
]])
# Output:
#   customer_id  tenure_months  charge_ratio  service_charge_interaction
# 0      M001              16               0.083333                  196.5
# 1      M002              36               0.027767                  539.4
# 2      M003               2               0.333333                   90.0
# 3      M004              42               0.019237                  882.0
