# File: python_surum_kontrolu.py
import platform
import sys

# The version of the active Python interpreter is read.
python_surumu = sys.version_info
# The path of the interpreter actually running the code is shown.
yorumlayici_yolu = sys.executable
# The operating system name is stored for diagnostic purposes.
isletim_sistemi = platform.platform()

print(
    f"Python version: {python_surumu.major}.{python_surumu.minor}.{python_surumu.micro}"
)
print(f"Interpreter path: {yorumlayici_yolu}")
print(f"Operating system: {isletim_sistemi}")

if python_surumu >= (3, 12):
    print("Environment status: Python version is suitable.")
else:
    print("Environment status: Install Python 3.12 or a newer version.")
