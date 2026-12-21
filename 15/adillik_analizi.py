# File: adillik_analizi.py
from collections import defaultdict

# Each record contains a prediction, the true label, and a group.
# Positive decision: prediction = 1 (customer receives the retention offer).
# Groups are visited in sorted order; output appears in the same order on every run.

def guvenli_oran(pay: int, payda: int) -> float:
    return pay / payda if payda else 0.0

def adillik_raporu_uret(kayitlar) -> None:
    grup_ozetleri = defaultdict(
        lambda: {"toplam": 0, "olumlu": 0, "hata": 0, "pozitif": 0, "dogru_pozitif": 0}
    )

    for kayit in kayitlar:
        ozet = grup_ozetleri[kayit["grup"]]
        ozet["toplam"] += 1
        ozet["olumlu"] += int(kayit["tahmin"] == 1)
        ozet["hata"] += int(kayit["tahmin"] != kayit["gercek"])
        if kayit["gercek"] == 1:
            ozet["pozitif"] += 1
            ozet["dogru_pozitif"] += int(kayit["tahmin"] == 1)

    oranlar = {}
    for grup in sorted(grup_ozetleri):
        ozet = grup_ozetleri[grup]
        olumlu_oran = guvenli_oran(ozet["olumlu"], ozet["toplam"])
        dpo = guvenli_oran(ozet["dogru_pozitif"], ozet["pozitif"])
        hata_orani = guvenli_oran(ozet["hata"], ozet["toplam"])
        oranlar[grup] = (olumlu_oran, dpo)
        print(f"{grup}: positive={olumlu_oran:.2f}, TPR={dpo:.2f}, error={hata_orani:.2f}")

    delta_dp = oranlar["A"][0] - oranlar["B"][0]
    delta_eo = oranlar["A"][1] - oranlar["B"][1]
    print(f"Demographic parity difference (A - B): {delta_dp:.2f}")
    print(f"Equal opportunity difference (A - B): {delta_eo:.2f}")

ornek_kayitlar = [
    {"grup": "A", "tahmin": 1, "gercek": 1},
    {"grup": "A", "tahmin": 1, "gercek": 0},
    {"grup": "A", "tahmin": 0, "gercek": 0},
    {"grup": "B", "tahmin": 1, "gercek": 1},
    {"grup": "B", "tahmin": 0, "gercek": 0},
    {"grup": "B", "tahmin": 0, "gercek": 0},
]
adillik_raporu_uret(ornek_kayitlar)
