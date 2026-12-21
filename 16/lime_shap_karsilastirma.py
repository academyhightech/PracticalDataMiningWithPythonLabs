from pathlib import Path

import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SAYISAL = ["tenure", "MonthlyCharges", "TotalCharges"]
KATEGORIK = ["Contract", "InternetService", "TeknikDestek"]
OZELLIKLER = SAYISAL + KATEGORIK

def veri_yolunu_bul(dosya_adi: str, en_fazla_derinlik: int = 6) -> Path:
    aday = Path.cwd()
    for _ in range(en_fazla_derinlik):
        olasi_yol = aday / "datasets" / dosya_adi
        if olasi_yol.exists():
            return olasi_yol
        aday = aday.parent
    raise FileNotFoundError(f"'{dosya_adi}' was not found under datasets/.")

veri = pd.read_csv(veri_yolunu_bul("telco_churn_synthetic.csv"))
hedef = (veri["Churn"] == "Yes").astype(int)
x_egitim, x_test, y_egitim, y_test = train_test_split(
    veri[OZELLIKLER], hedef, test_size=0.25, stratify=hedef, random_state=42
)
on_isleme = ColumnTransformer([
    ("sayisal", StandardScaler(), SAYISAL),
    ("kategorik", OneHotEncoder(handle_unknown="ignore"), KATEGORIK),
], verbose_feature_names_out=False)
model = Pipeline([("on_isleme", on_isleme),
                  ("model", LogisticRegression(max_iter=1000))])
model.fit(x_egitim, y_egitim)
musteri = x_test.iloc[[int(np.argmax(model.predict_proba(x_test)[:, 1]))]]
print(musteri.to_string(index=False))

# SHAP: log-odds contributions; one-hot columns are summed back to their original feature.
z_egitim = model["on_isleme"].transform(x_egitim)
arka_plan = shap.maskers.Independent(z_egitim, max_samples=len(z_egitim))
aciklama = shap.LinearExplainer(model["model"], arka_plan)(
    model["on_isleme"].transform(musteri))
ozgun_ad = [ad.split("_")[0] for ad in model["on_isleme"].get_feature_names_out()]
shap_ozet = pd.Series(aciklama.values[0]).groupby(ozgun_ad).sum()
log_odds = model.decision_function(musteri)[0]
print(f"f(x) = {log_odds:.3f} log-odds, probability = {1 / (1 + np.exp(-log_odds)):.3f}")
print(f"φ₀ = {aciklama.base_values[0]:.3f}, φ₀ + Σφ = "
      f"{aciklama.base_values[0] + shap_ozet.sum():.3f}")
for ad, deger in shap_ozet.sort_values(key=abs, ascending=False).items():
    print(f"  SHAP {ad:<16} {deger:+.3f}")

# LIME sees the categories as integer codes; they are converted back to text before prediction.
kodlar = {s: sorted(x_egitim[s].unique()) for s in KATEGORIK}

def tamsayiya(df: pd.DataFrame) -> np.ndarray:
    df = df.copy()
    for s in KATEGORIK:
        df[s] = df[s].map({k: i for i, k in enumerate(kodlar[s])})
    return df.to_numpy(dtype=float)

def tahmin_et(dizi: np.ndarray) -> np.ndarray:
    df = pd.DataFrame(dizi, columns=OZELLIKLER)
    for s in KATEGORIK:
        df[s] = [kodlar[s][int(i)] for i in df[s]]
    return model.predict_proba(df)

kategori_sira = [OZELLIKLER.index(s) for s in KATEGORIK]
kategori_adlari = dict(zip(kategori_sira, kodlar.values()))
for tohum in (42, 7):
    lime_aciklayici = LimeTabularExplainer(
        tamsayiya(x_egitim), feature_names=OZELLIKLER,
        categorical_features=kategori_sira, categorical_names=kategori_adlari,
        random_state=tohum,
    )
    sonuc = lime_aciklayici.explain_instance(
        tamsayiya(musteri)[0], tahmin_et, num_features=3)
    for kosul, agirlik in sonuc.as_list():
        print(f"  LIME (seed {tohum:>2}) {kosul:<26} {agirlik:+.3f}")
