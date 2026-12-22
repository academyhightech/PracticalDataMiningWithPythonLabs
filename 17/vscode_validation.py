# File: vscode_validation.py
import sys
import pandas as pd

# Make the interpreter selected by VS Code visible from inside the code.
print(f"VS Code interpreter: {sys.executable}")
# A small table confirms that the package is available in the active environment.
sample_frame = pd.DataFrame({"status": ["ready"], "check": [True]})
# The data frame is clearly displayed in the terminal output.
print(sample_frame.to_string(index=False))

if ".venv" in sys.executable.lower():
    print("VS Code is using the project environment.")
else:
    print("Check the interpreter selection.")
