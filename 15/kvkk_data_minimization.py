# File: kvkk_data_minimization.py
from dataclasses import dataclass, asdict

# Unnecessary personal fields are not passed into the model record.
# The phone number is shown only in masked form.

@dataclass
class SafeCustomerRecord:
    customer_code: str
    monthly_charge: float
    contract_months: int


def mask_phone(phone_number: str) -> str:
    return "*" * max(0, len(phone_number) - 4) + phone_number[-4:]

def minimize_for_model(raw_record: dict) -> dict:
    safe_record = SafeCustomerRecord(
        customer_code=raw_record["customer_code"],
        monthly_charge=raw_record["monthly_charge"],
        contract_months=raw_record["contract_months"],

    )
    return asdict(safe_record)

raw_record = {
    "customer_code": "M-1042",
    "full_name": "Emily Carter",
    "phone_number": "15550104567",
    "monthly_charge": 79.9,
    "contract_months": 18,
}
safe = minimize_for_model(raw_record)
for field, value in safe.items():
    print(f"{field}: {value}")
if "full_name" not in safe:
    print("Name field was not included in the model record.")
print("Support view:", mask_phone(raw_record["phone_number"]))
