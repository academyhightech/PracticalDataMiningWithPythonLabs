# File: dependency_check.py
from importlib.metadata import PackageNotFoundError, version
import sys

# The packages to check represent the project requirements.
package_names = ["pandas", "numpy", "scikit-learn", "jupyterlab"]
# The version information for each package is read safely.
found_packages = []
# The active interpreter is reported to show which project environment it comes from.
print(f"Active interpreter: {sys.executable}")

for package_name in package_names:
    try:
        package_version = version(package_name)
        found_packages.append(package_name)
        print(f"{package_name}: {package_version}")
    except PackageNotFoundError:
        print(f"MISSING PACKAGE: {package_name}")

if len(found_packages) == len(package_names):
    print("Dependency check passed.")
else:
    print("Install the missing packages with 'uv add'.")
