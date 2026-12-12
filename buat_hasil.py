"""Menyimpan hasil eksperimen (angka seperti di laporan) ke hasil_eksperimen.json."""
import json, sklearn, pandas as pd
from core import eksperimen_lengkap
bersih = pd.read_csv("online_shoppers_intention.csv").drop_duplicates().reset_index(drop=True)
out = eksperimen_lengkap(bersih)
out["versi_sklearn"] = sklearn.__version__
json.dump(out, open("hasil_eksperimen.json", "w"), indent=1)
print("tersimpan; sklearn", sklearn.__version__)
