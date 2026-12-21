# File: veri_bilimi_hazirlik.py
import sys
import pandas as pd

# The small dataset represents the Telco Churn context.
musteri_verisi = {
    "musteri_no": [101, 102, 103],
    "aylik_ucret": [79.90, 55.50, 102.30],
    "ayrildi_mi": [0, 1, 0],
}
# The dictionary is converted into a data frame for table operations.
musteri_cercevesi = pd.DataFrame(musteri_verisi)
# The interpreter path is reported to verify the environment's isolation.
yorumlayici_yolu = sys.executable

print(f"Active interpreter: {yorumlayici_yolu}")
print("\nCustomer table:")
print(musteri_cercevesi)
print(f"\nAverage monthly fee: {musteri_cercevesi['aylik_ucret'].mean():.2f}")

if musteri_cercevesi["ayrildi_mi"].isin([0, 1]).all():
    print("Target variable check passed.")
else:
    print("Unexpected value found in the target variable.")

if ".venv" in yorumlayici_yolu.lower():
    print("Virtual environment marker found.")
else:
    print("Check the interpreter path in the project settings.")
