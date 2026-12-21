# File: vscode_dogrulama.py
import sys
import pandas as pd

# Make the interpreter selected by VS Code visible from inside the code.
print(f"VS Code interpreter: {sys.executable}")
# A small table confirms that the package is available in the active environment.
ornek_cerceve = pd.DataFrame({"durum": ["hazır"], "kontrol": [True]})
# The data frame is clearly displayed in the terminal output.
print(ornek_cerceve.to_string(index=False))

if ".venv" in sys.executable.lower():
    print("VS Code is using the project environment.")
else:
    print("Check the interpreter selection.")
