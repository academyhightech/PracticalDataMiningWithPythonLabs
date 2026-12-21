import numpy as np
from sklearn.tree import DecisionTreeRegressor

# Generate simple nonlinear regression data
rastgeleUretici = np.random.RandomState(42)
girisDegerleri = np.sort(rastgeleUretici.rand(80, 1) * 10, axis=0)
hedefDegerler = np.sin(girisDegerleri).ravel() + rastgeleUretici.normal(0, 0.1, 80)

# Initial prediction: the mean of the target (constant model)
toplamTahmin = np.full(hedefDegerler.shape, hedefDegerler.mean())
ogrenmeOrani = 0.3
agacSayisi = 5
agacListesi = []

for adim in range(agacSayisi):
    # Compute the residual of the current total prediction
    artikHata = hedefDegerler - toplamTahmin

    # Fit a shallow tree (depth=2) to the residuals
    sigAgac = DecisionTreeRegressor(max_depth=2, random_state=42)
    sigAgac.fit(girisDegerleri, artikHata)
    agacListesi.append(sigAgac)

    # Scale the tree's prediction by the learning rate and add it to the total model
    toplamTahmin = toplamTahmin + ogrenmeOrani * sigAgac.predict(girisDegerleri)

    kalanHataKaresi = np.mean((hedefDegerler - toplamTahmin) ** 2)
    print(f"Step {adim + 1}: mean squared error = {kalanHataKaresi:.4f}")
