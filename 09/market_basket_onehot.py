# market_basket_onehot.py — Block 2: Converting to a one-hot transaction-item matrix
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder

# The list of 18 receipts from Block 1 is imported from the file in the same folder.
from market_basket_transactions import transactions_list

# TransactionEncoder converts variable-length item lists into a
# boolean matrix with a fixed set of columns.
itemEncoder = TransactionEncoder()
encodedArray = itemEncoder.fit(transactions_list).transform(transactions_list)

# Column names come automatically from the product names, in alphabetical order.
transaction_matrix = pd.DataFrame(encodedArray, columns=itemEncoder.columns_)

if __name__ == "__main__":
    print(transaction_matrix.shape)
    # Output: (18, 6)
    print(transaction_matrix.head(3))
    # Output:
    #    bread  butter  cheese   eggs    jam   milk
    # 0   True   False   False   True  False   True
    # 1   True    True   False  False  False  False
    # 2  False   False    True   True  False   True
