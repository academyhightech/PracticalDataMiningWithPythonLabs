import pandas as pd

base = pd.DataFrame({"id": [1, 2, 3], "churn": [1, 0, 0]})
events = pd.DataFrame({
    "id": [1, 1, 2, 3], "day": [3, 8, 6, 14]
})
early = events.loc[events.day <= 10]
raw = base.merge(early, how="left", on="id")
counts = early.groupby("id").size().rename("tickets")
panel = base.join(counts, on="id", validate="one_to_one")
panel["tickets"] = panel.tickets.fillna(0).astype(int)
assert panel.id.is_unique and len(panel) == len(base)
print(panel.tickets.tolist())
print(round(raw.churn.mean(), 3), round(panel.churn.mean(), 3))
