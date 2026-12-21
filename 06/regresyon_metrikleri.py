# regresyon_metrikleri.py
# Same MAE, different RMSE: the effect of one large error

from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

gercekFatura = [120, 85, 60, 150, 95]             # actual monthly bills (TL)
tahminler = {
    "Model A": [110, 90, 75, 140, 100],           # five small errors
    "Model B": [120, 85, 60, 150, 140],           # one large error (45 TL)
}
for modelAdi, tahmin in tahminler.items():
    print(
        f"{modelAdi}: MAE={mean_absolute_error(gercekFatura, tahmin):.2f}  "
        f"RMSE={root_mean_squared_error(gercekFatura, tahmin):.2f}  "
        f"R²={r2_score(gercekFatura, tahmin):.3f}"
    )
# Output:
# Model A: MAE=9.00  RMSE=9.75  R²=0.900
# Model B: MAE=9.00  RMSE=20.12  R²=0.572
