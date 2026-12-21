import numpy as np
import pandas as pd

# Threshold selection turns model predictions into business decisions.
# The campaign cost is calculated for each selected customer.
# The simplified revenue calculation must be validated with a real experiment.
def esik_sonuclarini_hesapla(
    gercek_etiketler: pd.Series,
    churn_olasiliklari: pd.Series,
    esik: float,
    kampanya_maliyeti: float = 35.0,
    kurtarma_degeri: float = 180.0,
) -> dict:
    secilenler = churn_olasiliklari >= esik
    gercek_riskliler = gercek_etiketler.astype(int) == 1
    dogru_secimler = (secilenler & gercek_riskliler).sum()

    secilen_musteri = int(secilenler.sum())
    maliyet = secilen_musteri * kampanya_maliyeti
    beklenen_deger = dogru_secimler * kurtarma_degeri - maliyet

    return {
        "esik": esik,
        "secilen_musteri": secilen_musteri,
        "dogru_secim": int(dogru_secimler),
        "net_deger": round(float(beklenen_deger), 2),
    }

rng = np.random.default_rng(42)
n = 500
gercek_etiketler = pd.Series(rng.choice([0, 1], size=n, p=[0.73, 0.27]))
churn_olasiliklari = pd.Series(
    np.clip(gercek_etiketler * 0.4 + rng.random(n) * 0.6, 0, 1)
)
sonuc = esik_sonuclarini_hesapla(gercek_etiketler, churn_olasiliklari, esik=0.55)
print(sonuc)
