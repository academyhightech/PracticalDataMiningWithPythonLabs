# File: veri_kaymasi_izleme.py
from statistics import mean

# Represents the training data from the reference period.
# Represents new production records from the current period.
# Only inputs are monitored: this is a data (input) drift check.
# If the threshold is exceeded, a human review is triggered.

def ortalama_farki_hesapla(referans_degerler, guncel_degerler) -> float:
    return abs(mean(referans_degerler) - mean(guncel_degerler))

def kayma_raporu_uret(referans_degerler, guncel_degerler, esik: float) -> None:
    fark = ortalama_farki_hesapla(referans_degerler, guncel_degerler)
    durum = "UYARI" if fark > esik else "NORMAL"

    print(f"Reference mean: {mean(referans_degerler):.2f}")
    print(f"Current mean: {mean(guncel_degerler):.2f}")
    print(f"Drift difference: {fark:.2f} | Status: {durum}")
    if durum == "UYARI":
        print("Human review is required.")

referans_aylik_ucret = [45, 51, 54, 62, 67]
guncel_aylik_ucret = [58, 64, 71, 76, 82]
kayma_raporu_uret(referans_aylik_ucret, guncel_aylik_ucret, esik=8.0)
