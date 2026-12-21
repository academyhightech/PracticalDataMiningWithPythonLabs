# File: ch13_shap_global_aciklama.py
# SHAP examines the random forest's behavior across the entire test dataset.
# The plot shows the directional contributions of features to the prediction.

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from ch13_kara_kutu_model import kara_kutu_modeli, test_ozellikleri

# shap.Explainer recognizes tree models and selects TreeExplainer.
aciklayici = shap.Explainer(kara_kutu_modeli)
# Explanation object: (customer, feature, class); class 1 = churn.
aciklama = aciklayici(test_ozellikleri)[:, :, 1]
print(f"Explainer: {type(aciklayici).__name__}")

shap.plots.beeswarm(aciklama, show=False, color_bar_label="Feature value")
renk_cubugu = plt.gcf().axes[-1]
renk_cubugu.set_yticklabels(["Low", "High"])
plt.title("Global SHAP summary (100 test customers)")
plt.xlabel("SHAP value (contribution to churn probability)")
plt.tight_layout()
plt.savefig("ch13_shap_global_ozet.png", dpi=200)
plt.close()

ortalama_mutlak_katki = pd.DataFrame({
    "özellik": test_ozellikleri.columns,
    "ortalama_mutlak_shap": np.abs(aciklama.values).mean(axis=0)
}).sort_values("ortalama_mutlak_shap", ascending=False)
print(ortalama_mutlak_katki.round(3).to_string(index=False))

# Reading the summary plot: the direction of the relationship between value and contribution
for sira, ozellik_adi in enumerate(test_ozellikleri.columns):
    r = np.corrcoef(test_ozellikleri[ozellik_adi], aciklama.values[:, sira])[0, 1]
    print(f"{ozellik_adi}: value–SHAP correlation {r:+.2f}")
