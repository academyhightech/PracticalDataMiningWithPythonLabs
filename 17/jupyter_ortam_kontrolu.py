# File: jupyter_ortam_kontrolu.py
# %% Cell 1: checks the Python interpreter used by the kernel.
import sys
import pandas as pd
import numpy as np

print(f"Kernel interpreter: {sys.executable}")

# %% Cell 2: package versions are verified separately in the interactive environment.
print(f"pandas version: {pd.__version__}")
print(f"numpy version: {np.__version__}")

# %% Cell 3: a small table shows that the kernel can access the data science packages.
deneme_cercevesi = pd.DataFrame(
    {"musteri": ["Elif", "Yasemin", "Bahar"], "aylik_ucret": [70, 90, 65]}
)
print(deneme_cercevesi)
