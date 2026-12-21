# market_basket_onehot.py — Block 2: Converting to a one-hot transaction-item matrix
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder

# The list of 18 receipts from Block 1 is imported from the file in the same folder.
from market_basket_islem_verisi import islemListesi

# TransactionEncoder converts variable-length item lists into a
# boolean matrix with a fixed set of columns.
urunKodlayici = TransactionEncoder()
kodlanmisDizi = urunKodlayici.fit(islemListesi).transform(islemListesi)

# Column names come automatically from the product names, in alphabetical order.
islemMatrisi = pd.DataFrame(kodlanmisDizi, columns=urunKodlayici.columns_)

if __name__ == "__main__":
    print(islemMatrisi.shape)
    # Output: (18, 6)
    print(islemMatrisi.head(3))
    # Output:
    #    ekmek  peynir  recel    sut  tereyagi  yumurta
    # 0   True   False  False   True     False     True
    # 1   True   False  False  False      True    False
    # 2  False    True  False   True     False     True
