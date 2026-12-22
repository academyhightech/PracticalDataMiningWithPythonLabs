# File: environment_validation.py
from dataclasses import dataclass
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
import sys

# Distribution name (as written in uv add) -> module name (as written in import).
REQUIRED_PACKAGES = {
    "pandas": "pandas",
    "numpy": "numpy",
    "scipy": "scipy",
    "scikit-learn": "sklearn",
    "imbalanced-learn": "imblearn",
    "xgboost": "xgboost",
    "lightgbm": "lightgbm",
    "optuna": "optuna",
    "shap": "shap",
    "lime": "lime",
    "mlxtend": "mlxtend",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "jupyterlab": "jupyterlab",
    "ipykernel": "ipykernel",
}

@dataclass
class EnvironmentReport:
    """Holds the summary result of the installation check."""

    python_version: str
    python_compatible: bool
    interpreter_path: str
    missing_packages: list[str]

def get_package_version(distribution_name: str, module_name: str) -> str | None:
    """Returns the package version if it is installed and can be imported; otherwise returns None."""
    try:
        package_version = version(distribution_name)
    except PackageNotFoundError:
        return None
    try:
        import_module(module_name)
    except Exception as exc:
        raise RuntimeError(f"{distribution_name} is installed but failed to import: {exc}") from exc
    return package_version

def build_environment_report() -> EnvironmentReport:
    """Checks the Python version and all of the book's packages."""
    missing_packages = []

    # For each package, the version is read and the module is actually imported.
    for distribution_name, module_name in REQUIRED_PACKAGES.items():
        package_version = get_package_version(distribution_name, module_name)
        if package_version is None:
            missing_packages.append(distribution_name)
        else:
            print(f"{distribution_name:<17}{package_version}")

    # The version is compared as a numeric tuple, not as text.
    current_version = sys.version_info
    return EnvironmentReport(
        python_version=".".join(map(str, current_version[:3])),
        python_compatible=sys.version_info >= (3, 12),
        interpreter_path=sys.executable,
        missing_packages=missing_packages,
    )

def validate_telco_sample() -> None:
    """Performs a basic data check on a small Telco Churn table."""
    import pandas as pd

    # This dictionary is a safe mini example used before the real dataset.
    telco_data = {
        "customer_id": [201, 202, 203, 204],
        "monthly_charge": [45.0, 89.5, 65.0, 110.0],
        "churned": [0, 1, 0, 1],
    }
    # The data frame is created for table operations.
    telco_frame = pd.DataFrame(telco_data)
    # The binary structure of the target variable is validated.
    target_is_valid = telco_frame["churned"].isin([0, 1]).all()

    print("\nTelco sample data summary:")
    print(telco_frame.describe().round(2))
    print(f"Is the target variable valid? {target_is_valid}")

def main() -> None:
    """Runs all environment checks in sequence."""
    environment_report = build_environment_report()
    print(f"\nPython version: {environment_report.python_version}")
    print(f"Interpreter path: {environment_report.interpreter_path}")

    if environment_report.python_compatible:
        print("Python version is compatible (3.12 or later).")
    else:
        print("Python 3.12 or later is required: uv python install 3.13")
        return
    if environment_report.missing_packages:
        missing_list = " ".join(environment_report.missing_packages)
        print(f"Missing packages: {missing_list}")
        print(f"To install: uv add {missing_list}")
        return

    validate_telco_sample()
    print("\nEnvironment validation completed successfully.")

if __name__ == "__main__":
    main()
