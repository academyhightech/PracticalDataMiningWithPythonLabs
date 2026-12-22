from pathlib import Path

import pandas as pd

def find_dataset(file_name: str, max_depth_to_search: int = 6) -> Path:
    folder = Path.cwd()
    for _ in range(max_depth_to_search):
        candidate_path = folder / "datasets" / file_name
        if candidate_path.exists():
            return candidate_path
        folder = folder.parent
    raise FileNotFoundError(f"'{file_name}' was not found under datasets/.")

# The churn rate is calculated for each contract type.
# The percentage value is converted into a format a manager can read.
# The highest-risk group is also displayed.
def find_riskiest_group(data_frame: pd.DataFrame) -> pd.Series:
    rates = data_frame.groupby("Contract")["Churn"].apply(
        lambda churn_value: (churn_value == "Yes").mean()
    )
    print((rates * 100).round(1))
    print(f"Highest-risk group: {rates.idxmax()}")
    return rates

data_frame = pd.read_csv(find_dataset("telco_churn_synthetic.csv"))
find_riskiest_group(data_frame)
