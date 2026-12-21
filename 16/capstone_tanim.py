from dataclasses import dataclass

# Keeps the project's business goal in one place.
# Type hints help catch misuse early.
# Values: campaign cost 35 TL, value of a retained customer 180 TL.
@dataclass
class ProjeHedefi:
    hedef_metrik: str
    kampanya_maliyeti: float
    kurtarilan_musteri_degeri: float

hedef = ProjeHedefi("PR-AUC", 35.0, 180.0)
print(f"Metric: {hedef.hedef_metrik}")
print(f"Net value: {hedef.kurtarilan_musteri_degeri - hedef.kampanya_maliyeti:.0f} TL")
