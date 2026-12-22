# market_basket_transactions.py — Block 1: Synthetic market basket transaction data
# Each sublist represents the products a customer bought in a single visit.
# The data was constructed by hand for teaching purposes (it has no connection
# to the book's Telco Churn dataset). Later blocks import the list from this file.

transactions_list = [
    ["bread", "milk", "eggs"],
    ["bread", "butter"],
    ["milk", "eggs", "cheese"],
    ["bread", "milk", "butter", "eggs"],
    ["cheese", "eggs"],
    ["bread", "milk"],
    ["bread", "butter", "jam"],
    ["milk", "eggs"],
    ["bread", "milk", "eggs", "cheese"],
    ["butter", "jam"],
    ["bread", "butter", "milk"],
    ["eggs", "cheese", "milk"],
    ["bread", "milk", "eggs"],
    ["bread", "jam"],
    ["milk", "cheese"],
    ["bread", "milk", "eggs", "butter"],
    ["eggs", "milk"],
    ["bread", "butter"],
]

if __name__ == "__main__":
    # The total transaction count will later serve as the denominator in support calculations.
    totalTransactions = len(transactions_list)
    print(f"Total number of transactions: {totalTransactions}")
    # Output: Total number of transactions: 18
