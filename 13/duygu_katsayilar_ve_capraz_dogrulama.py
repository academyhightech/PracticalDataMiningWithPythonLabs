from sklearn.model_selection import LeaveOneOut, StratifiedKFold, cross_val_score

# This block continues bolum12_kod04; the trained pipeline is taken from there.
# The import also runs kod04 and prints its output first.
from duygu_analizi_boru_hatti import (
    duygu_boru_hatti, duygu_etiketleri, test_yorumlari, yorumlar,
)
vektorlestirici = duygu_boru_hatti.named_steps["tfidf"]
siniflandirici = duygu_boru_hatti.named_steps["siniflandirici"]
terimler = vektorlestirici.get_feature_names_out()
katsayilar = siniflandirici.coef_[0]

# 1) Coefficients: terms with equal coefficients are listed alphabetically.
olumsuz = sorted(zip(katsayilar, terimler))[:3]
olumlu = sorted(zip(-katsayilar, terimler))[:3]
print("Most negative:", ", ".join(f"{t} ({k:+.3f})" for k, t in olumsuz))
print("Most positive:", ", ".join(f"{t} ({-k:+.3f})" for k, t in olumlu))
print(f"Intercept: {siniflandirici.intercept_[0]:+.3f}")

# 2) How many tokens of the test reviews are in the training vocabulary?
analizci = vektorlestirici.build_analyzer()
for yorum in test_yorumlari:
    tokenlar = analizci(yorum)
    bilinen = [t for t in tokenlar if t in vektorlestirici.vocabulary_]
    print(f"{len(bilinen)}/{len(tokenlar)} in vocabulary: {bilinen}")

# 3) Cross-validation on all 8 reviews (refit in every fold).
katmanli = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
skorlar = cross_val_score(duygu_boru_hatti, yorumlar, duygu_etiketleri, cv=katmanli)
print("4-fold accuracies:", skorlar.round(3).tolist())
print(f"Mean: {skorlar.mean():.3f} ± {skorlar.std():.3f}")
birini_disarida = cross_val_score(
    duygu_boru_hatti, yorumlar, duygu_etiketleri, cv=LeaveOneOut()
)
print(f"Leave-one-out accuracy: {birini_disarida.mean():.3f}")
