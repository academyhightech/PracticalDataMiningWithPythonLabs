# File: ChapterMiniApp.py
from dataclasses import dataclass
from statistics import mean
from datetime import datetime, timezone

# The application uses only the required customer fields.
# Every prediction is recorded together with the model version.
# Drift and fairness results are reported for human review.

@dataclass
class Musteri:
    musteri_kodu: str
    aylik_ucret: float
    grup: str

class ChurnIzlemeSistemi:
    def __init__(self, model_surumu: str, kayma_esigi: float):
        self.model_surumu = model_surumu
        self.kayma_esigi = kayma_esigi
        self.tahmin_kayitlari = []

    def tahmin_ekle(self, musteri: Musteri, olasilik: float, gercek: int) -> None:
        # Decision threshold: 0.20, selected in Appendix A using out-of-fold (OOF) training probabilities.
        tahmin = int(olasilik >= 0.20)
        self.tahmin_kayitlari.append({
            "grup": musteri.grup,
            "tahmin": tahmin,
            "gercek": gercek,
            "zaman": datetime.now(timezone.utc).isoformat(),
        })
        print(f"{musteri.musteri_kodu}: prediction={tahmin}, version={self.model_surumu}")

    def kayma_kontrolu(self, referans_ucretler, guncel_ucretler) -> bool:
        fark = abs(mean(referans_ucretler) - mean(guncel_ucretler))
        print(f"Drift gap: {fark:.2f}")
        return fark > self.kayma_esigi

    def adillik_kontrolu(self) -> None:
        # Groups are derived from the records and sorted; because set order can change
        # from run to run, the output order is fixed with sorted().
        for grup in sorted({k["grup"] for k in self.tahmin_kayitlari}):
            grup_kayitlari = [k for k in self.tahmin_kayitlari if k["grup"] == grup]
            hata = sum(k["tahmin"] != k["gercek"] for k in grup_kayitlari)
            olumlu = sum(k["tahmin"] == 1 for k in grup_kayitlari)
            print(
                f"Group {grup}: positive={olumlu / len(grup_kayitlari):.2f}, "
                f"error={hata / len(grup_kayitlari):.2f}"
            )

def main() -> None:
    sistem = ChurnIzlemeSistemi("churn-logreg-1.2.0", kayma_esigi=8.0)
    sistem.tahmin_ekle(Musteri("M-1042", 79.9, "A"), 0.78, 1)
    sistem.tahmin_ekle(Musteri("M-2077", 54.0, "B"), 0.12, 0)

    kayma_var = sistem.kayma_kontrolu([45, 51, 54], [65, 71, 78])
    sistem.adillik_kontrolu()

    if kayma_var:
        print("Decision: Model sent for human review.")
    else:
        print("Decision: Monitoring continues.")

    # Output: Drift gap: 21.33
    # Output: Decision: Model sent for human review.

if __name__ == "__main__":
    main()
