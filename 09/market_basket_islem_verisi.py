# market_basket_islem_verisi.py — Block 1: Synthetic market basket transaction data
# Each sublist represents the products a customer bought in a single visit.
# The data was constructed by hand for teaching purposes (it has no connection
# to the book's Telco Churn dataset). Later blocks import the list from this file.

islemListesi = [
    ["ekmek", "sut", "yumurta"],
    ["ekmek", "tereyagi"],
    ["sut", "yumurta", "peynir"],
    ["ekmek", "sut", "tereyagi", "yumurta"],
    ["peynir", "yumurta"],
    ["ekmek", "sut"],
    ["ekmek", "tereyagi", "recel"],
    ["sut", "yumurta"],
    ["ekmek", "sut", "yumurta", "peynir"],
    ["tereyagi", "recel"],
    ["ekmek", "tereyagi", "sut"],
    ["yumurta", "peynir", "sut"],
    ["ekmek", "sut", "yumurta"],
    ["ekmek", "recel"],
    ["sut", "peynir"],
    ["ekmek", "sut", "yumurta", "tereyagi"],
    ["yumurta", "sut"],
    ["ekmek", "tereyagi"],
]

if __name__ == "__main__":
    # The total transaction count will later serve as the denominator in support calculations.
    toplamIslemSayisi = len(islemListesi)
    print(f"Total number of transactions: {toplamIslemSayisi}")
    # Output: Total number of transactions: 18
