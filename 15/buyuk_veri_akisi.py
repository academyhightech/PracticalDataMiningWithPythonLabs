# File: buyuk_veri_akisi.py
import csv
import random
from collections import Counter
from pathlib import Path

# Records are read one at a time instead of loading the large file at once.
# The counter tracks the distribution of churn status.
# Malformed rows do not stop the entire process.
# In production, this file comes from an external source; here a small
# sample file is generated synthetically to demonstrate the streaming logic.

def ornek_veri_dosyasi_olustur(dosya_yolu: Path, kayit_sayisi: int = 500) -> None:
    rastgele = random.Random(42)
    with dosya_yolu.open("w", encoding="utf-8", newline="") as dosya:
        yazici = csv.DictWriter(dosya, fieldnames=["MusteriKodu", "Churn"])
        yazici.writeheader()
        for i in range(kayit_sayisi):
            durum = "Yes" if rastgele.random() < 0.27 else "No"
            yazici.writerow({"MusteriKodu": f"M-{i:04d}", "Churn": durum})
        # A short row with a missing field, as may occur in real data, is appended.
        dosya.write("M-HATALI\n")

def kayitlari_oku(dosya_yolu: Path):
    with dosya_yolu.open("r", encoding="utf-8", newline="") as dosya:
        for satir in csv.DictReader(dosya):
            yield satir

def ozet_uret(dosya_yolu: Path) -> None:
    kayip_sayac = Counter()
    toplam_kayit = 0
    atlanan_kayit = 0

    for kayit in kayitlari_oku(dosya_yolu):
        # For a short row, DictReader sets the missing field to None; no KeyError is raised.
        kayip_durumu = (kayit.get("Churn") or "").strip()
        if not kayip_durumu:
            atlanan_kayit += 1
            continue
        kayip_sayac[kayip_durumu] += 1
        toplam_kayit += 1

    print(f"Processed records: {toplam_kayit}")
    print(f"Skipped records: {atlanan_kayit}")
    print(f"Churn distribution: {dict(kayip_sayac)}")

if __name__ == "__main__":
    ornek_dosya = Path("telco_churn_ornek.csv")
    ornek_veri_dosyasi_olustur(ornek_dosya)
    ozet_uret(ornek_dosya)
