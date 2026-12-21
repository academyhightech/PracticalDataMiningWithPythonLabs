from pathlib import Path

import pandas as pd

# The data path is built in an OS-independent way; the file is searched for
# under datasets/, starting from the current folder and moving up to parent folders.
def veri_yolunu_bul(dosya_adi: str, en_fazla_derinlik: int = 6) -> Path:
    aday = Path.cwd()
    for _ in range(en_fazla_derinlik):
        olasi_yol = aday / "datasets" / dosya_adi
        if olasi_yol.exists():
            return olasi_yol
        aday = aday.parent
    raise FileNotFoundError(f"'{dosya_adi}' was not found under datasets/.")

# The presence of the target column is verified before training.
def telco_verisini_yukle(dosya_yolu: Path) -> pd.DataFrame:
    veri_cercevesi = pd.read_csv(dosya_yolu)
    if "Churn" not in veri_cercevesi.columns:
        raise ValueError("The data must contain the 'Churn' target column.")
    return veri_cercevesi

def veri_ozeti_yazdir(veri_cercevesi: pd.DataFrame) -> None:
    churn_orani = (veri_cercevesi["Churn"] == "Yes").mean()
    print(f"Row count: {len(veri_cercevesi)}")
    print(f"Column count: {veri_cercevesi.shape[1]}")
    print(f"Missing cell count: {veri_cercevesi.isna().sum().sum()}")
    print(f"Churn rate: %{churn_orani * 100:.1f}")

# The book's registered synthetic dataset (see datasets/registry.yaml).
veri_cercevesi = telco_verisini_yukle(veri_yolunu_bul("telco_churn_synthetic.csv"))
veri_ozeti_yazdir(veri_cercevesi)
