import pandas as pd
import numpy as np

# Creating a Telco Churn-like raw dataset sample
musteriVerisi = pd.DataFrame({
    "musteriId": ["M001", "M002", "M003", "M004"],
    "sozlesmeBaslangic": pd.to_datetime(
        ["2023-01-15", "2021-06-01", "2024-03-10", "2020-11-20"]
    ),
    "aylikUcret": [65.50, 89.90, 45.00, 110.25],
    "toplamUcret": [786.00, 3237.60, 135.00, 5731.00],
    "hizmetSayisi": [3, 6, 2, 8],
})

# Reference date: the day the data was collected (analysis time)
referansTarih = pd.Timestamp("2024-06-01")

# 1) Date parsing: number of months since contract start (tenure)
musteriVerisi["musteriKidemAy"] = (
    (referansTarih - musteriVerisi["sozlesmeBaslangic"]).dt.days // 30
)

# 2) Ratio feature: monthly charge to total charge ratio (spending intensity)
musteriVerisi["ucretOraniAylikToplam"] = (
    musteriVerisi["aylikUcret"] / musteriVerisi["toplamUcret"]
)

# 3) Interaction feature: product of number of services and monthly charge
#    (represents high-service, high-charge customers in a single column)
musteriVerisi["hizmetUcretEtkilesimi"] = (
    musteriVerisi["hizmetSayisi"] * musteriVerisi["aylikUcret"]
)

print(musteriVerisi[[
    "musteriId", "musteriKidemAy", "ucretOraniAylikToplam", "hizmetUcretEtkilesimi"
]])
# Output:
#   musteriId  musteriKidemAy  ucretOraniAylikToplam  hizmetUcretEtkilesimi
# 0      M001              16               0.083333                  196.5
# 1      M002              36               0.027767                  539.4
# 2      M003               2               0.333333                   90.0
# 3      M004              42               0.019237                  882.0
