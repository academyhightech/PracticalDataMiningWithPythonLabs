from pathlib import Path

import pandas as pd

def veri_yolunu_bul(dosya_adi: str, en_fazla_derinlik: int = 6) -> Path:
    aday = Path.cwd()
    for _ in range(en_fazla_derinlik):
        olasi_yol = aday / "datasets" / dosya_adi
        if olasi_yol.exists():
            return olasi_yol
        aday = aday.parent
    raise FileNotFoundError(f"'{dosya_adi}' was not found under datasets/.")

# The churn rate is calculated for each contract type.
# The percentage value is converted into a format a manager can read.
# The highest-risk group is also displayed.
def riskli_grubu_bul(veri_cercevesi: pd.DataFrame) -> pd.Series:
    oranlar = veri_cercevesi.groupby("Contract")["Churn"].apply(
        lambda churn_degeri: (churn_degeri == "Yes").mean()
    )
    print((oranlar * 100).round(1))
    print(f"Highest-risk group: {oranlar.idxmax()}")
    return oranlar

veri_cercevesi = pd.read_csv(veri_yolunu_bul("telco_churn_synthetic.csv"))
riskli_grubu_bul(veri_cercevesi)
