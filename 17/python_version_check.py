# File: python_version_check.py
import platform
import sys

# The version of the active Python interpreter is read.
python_version = sys.version_info
# The path of the interpreter actually running the code is shown.
interpreter_path = sys.executable
# The operating system name is stored for diagnostic purposes.
operating_system = platform.platform()

print(
    f"Python version: {python_version.major}.{python_version.minor}.{python_version.micro}"
)
print(f"Interpreter path: {interpreter_path}")
print(f"Operating system: {operating_system}")

if python_version >= (3, 12):
    print("Environment status: Python version is suitable.")
else:
    print("Environment status: Install Python 3.12 or a newer version.")
