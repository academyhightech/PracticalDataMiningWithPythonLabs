from pathlib import Path

import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def veri_yolunu_bul(dosya_adi: str, en_fazla_derinlik: int = 6) -> Path:
    aday = Path.cwd()
    for _ in range(en_fazla_derinlik):
        olasi_yol = aday / "datasets" / dosya_adi
        if olasi_yol.exists():
            return olasi_yol
        aday = aday.parent
    raise FileNotFoundError(f"'{dosya_adi}' was not found under datasets/.")

SAYISAL = ["tenure", "MonthlyCharges", "TotalCharges"]
KATEGORIK = ["Contract", "InternetService", "TeknikDestek"]

# SHAP values are summed per original column (one-hot columns are merged).
# The mean of the absolute values across test customers is written to the report.
def yonetici_raporu_yaz(etkiler: pd.Series, rapor_yolu: Path) -> None:
    satirlar = ["# Telco Churn XAI Report", "", "## Most influential factors (test set)"]
    for ozellik, etki in etkiler.items():
        satirlar.append(f"- {ozellik}: mean |SHAP| {etki:.3f} (log-odds)")
    rapor_yolu.write_text("\n".join(satirlar), encoding="utf-8")
    print(f"Report created: {rapor_yolu}")

veri = pd.read_csv(veri_yolunu_bul("telco_churn_synthetic.csv"))
hedef = (veri["Churn"] == "Yes").astype(int)
x_egitim, x_test, y_egitim, y_test = train_test_split(
    veri[SAYISAL + KATEGORIK], hedef, test_size=0.25, stratify=hedef,
    random_state=42,
)
on_isleme = ColumnTransformer([
    ("sayisal", StandardScaler(), SAYISAL),
    ("kategorik", OneHotEncoder(handle_unknown="ignore"), KATEGORIK),
], verbose_feature_names_out=False)
model = Pipeline([("on_isleme", on_isleme),
                  ("model", LogisticRegression(max_iter=1000))])
model.fit(x_egitim, y_egitim)  # The model sees only the training set.

# The background is the training set; the explained rows are test customers.
z_egitim = model["on_isleme"].transform(x_egitim)
z_test = model["on_isleme"].transform(x_test)
arka_plan = shap.maskers.Independent(z_egitim, max_samples=len(z_egitim))
aciklayici = shap.LinearExplainer(model["model"], arka_plan)
shap_degerleri = aciklayici(z_test).values

sutun_adlari = model["on_isleme"].get_feature_names_out()
ozgun_ad = [ad.split("_")[0] for ad in sutun_adlari]
sutun_shap = pd.DataFrame(shap_degerleri.T, index=sutun_adlari)
ozgun_shap = sutun_shap.groupby(ozgun_ad).sum()  # row: feature, column: customer
etkiler = ozgun_shap.abs().mean(axis=1).sort_values(ascending=False)

rapor_yolu = Path("xai_raporu.md")
yonetici_raporu_yaz(etkiler, rapor_yolu)
print(rapor_yolu.read_text(encoding="utf-8"))
