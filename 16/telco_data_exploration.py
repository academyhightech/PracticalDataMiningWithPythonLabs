from pathlib import Path

import pandas as pd

# The data path is built in an OS-independent way; the file is searched for
# under datasets/, starting from the current folder and moving up to parent folders.
def find_dataset(file_name: str, max_depth_to_search: int = 6) -> Path:
    folder = Path.cwd()
    for _ in range(max_depth_to_search):
        candidate_path = folder / "datasets" / file_name
        if candidate_path.exists():
            return candidate_path
        folder = folder.parent
    raise FileNotFoundError(f"'{file_name}' was not found under datasets/.")

# The presence of the target column is verified before training.
def load_telco_data(file_path: Path) -> pd.DataFrame:
    data_frame = pd.read_csv(file_path)
    if "Churn" not in data_frame.columns:
        raise ValueError("The data must contain the 'Churn' target column.")
    return data_frame

def print_data_summary(data_frame: pd.DataFrame) -> None:
    churn_rate = (data_frame["Churn"] == "Yes").mean()
    print(f"Row count: {len(data_frame)}")
    print(f"Column count: {data_frame.shape[1]}")
    print(f"Missing cell count: {data_frame.isna().sum().sum()}")
    print(f"Churn rate: {churn_rate:.1%}")

# Synthetic data supplied in datasets/telco_churn_synthetic.csv.
data_frame = load_telco_data(find_dataset("telco_churn_synthetic.csv"))
print_data_summary(data_frame)
