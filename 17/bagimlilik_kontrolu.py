# File: bagimlilik_kontrolu.py
from importlib.metadata import PackageNotFoundError, version
import sys

# The packages to check represent the project requirements.
paket_adlari = ["pandas", "numpy", "scikit-learn", "jupyterlab"]
# The version information for each package is read safely.
bulunan_paketler = []
# The active interpreter is reported to show which project environment it comes from.
print(f"Active interpreter: {sys.executable}")

for paket_adi in paket_adlari:
    try:
        paket_surumu = version(paket_adi)
        bulunan_paketler.append(paket_adi)
        print(f"{paket_adi}: {paket_surumu}")
    except PackageNotFoundError:
        print(f"MISSING PACKAGE: {paket_adi}")

if len(bulunan_paketler) == len(paket_adlari):
    print("Dependency check passed.")
else:
    print("Install the missing packages with 'uv add'.")
