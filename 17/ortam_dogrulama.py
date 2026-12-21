# File: ortam_dogrulama.py
from dataclasses import dataclass
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
import sys

# Distribution name (as written in uv add) -> module name (as written in import).
ZORUNLU_PAKETLER = {
    "pandas": "pandas",
    "numpy": "numpy",
    "scipy": "scipy",
    "scikit-learn": "sklearn",
    "imbalanced-learn": "imblearn",
    "xgboost": "xgboost",
    "lightgbm": "lightgbm",
    "optuna": "optuna",
    "shap": "shap",
    "lime": "lime",
    "mlxtend": "mlxtend",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "jupyterlab": "jupyterlab",
    "ipykernel": "ipykernel",
}

@dataclass
class OrtamRaporu:
    """Holds the summary result of the installation check."""

    python_surumu: str
    python_uygun: bool
    yorumlayici_yolu: str
    eksik_paketler: list[str]

def paket_surumu_getir(dagitim_adi: str, modul_adi: str) -> str | None:
    """Returns the package version if it is installed and can be imported; otherwise returns None."""
    try:
        paket_surumu = version(dagitim_adi)
        import_module(modul_adi)
    except (PackageNotFoundError, ImportError):
        return None
    return paket_surumu

def ortam_raporu_olustur() -> OrtamRaporu:
    """Checks the Python version and all of the book's packages."""
    eksik_paketler = []

    # For each package, the version is read and the module is actually imported.
    for dagitim_adi, modul_adi in ZORUNLU_PAKETLER.items():
        paket_surumu = paket_surumu_getir(dagitim_adi, modul_adi)
        if paket_surumu is None:
            eksik_paketler.append(dagitim_adi)
        else:
            print(f"{dagitim_adi:<17}{paket_surumu}")

    # The version is compared as a numeric tuple, not as text.
    surum = sys.version_info
    return OrtamRaporu(
        python_surumu=f"{surum.major}.{surum.minor}.{surum.micro}",
        python_uygun=sys.version_info >= (3, 12),
        yorumlayici_yolu=sys.executable,
        eksik_paketler=eksik_paketler,
    )

def telco_ornek_verisini_dogrula() -> None:
    """Performs a basic data check on a small Telco Churn table."""
    import pandas as pd

    # This dictionary is a safe mini example used before the real dataset.
    telco_verisi = {
        "musteri_no": [201, 202, 203, 204],
        "aylik_ucret": [45.0, 89.5, 65.0, 110.0],
        "ayrildi_mi": [0, 1, 0, 1],
    }
    # The data frame is created for table operations.
    telco_cercevesi = pd.DataFrame(telco_verisi)
    # The binary structure of the target variable is validated.
    hedef_gecerli_mi = telco_cercevesi["ayrildi_mi"].isin([0, 1]).all()

    print("\nTelco sample data summary:")
    print(telco_cercevesi.describe().round(2))
    print(f"Is the target variable valid? {hedef_gecerli_mi}")

def ana_program() -> None:
    """Runs all environment checks in sequence."""
    ortam_raporu = ortam_raporu_olustur()
    print(f"\nPython version: {ortam_raporu.python_surumu}")
    print(f"Interpreter path: {ortam_raporu.yorumlayici_yolu}")

    if ortam_raporu.python_uygun:
        print("Python version is compatible (3.12 or later).")
    else:
        print("Python 3.12 or later is required: uv python install 3.13")

    if ortam_raporu.eksik_paketler:
        eksik_liste = " ".join(ortam_raporu.eksik_paketler)
        print(f"Missing packages: {eksik_liste}")
        print(f"To install: uv add {eksik_liste}")
        return

    telco_ornek_verisini_dogrula()
    print("\nEnvironment validation completed successfully.")

if __name__ == "__main__":
    ana_program()
