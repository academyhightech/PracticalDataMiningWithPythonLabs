import pandas as pd


class CafeDemand:
    def __init__(self):
        self.goal = "Reduce sandwich waste"
        self.data = pd.DataFrame({
            "day": ["Monday", "Tuesday", "Wednesday", "Thursday"],
            "product": ["Sandwich"] * 4,
            "sold": [38, 44, 29, 47],
            "stockout": [False, False, False, True],
            "exam_week": [False, True, False, True],
        })

    def missing_count(self):
        return self.data.isna().sum().sum()

    def mean_sales(self):
        return self.data.groupby("exam_week")["sold"].mean()

    def report(self):
        print("Goal:", self.goal)
        print("Missing values:", self.missing_count())
        print("Mean sales by exam status:")
        print(self.mean_sales())
        print("Stockouts:")
        mask = self.data["stockout"]
        print(self.data.loc[mask, ["day", "sold"]])


if __name__ == "__main__":
    CafeDemand().report()
