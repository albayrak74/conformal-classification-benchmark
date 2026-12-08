"""Unpack the released results (results/*.csv.gz) into the per-file folders that the analysis
scripts read (results_ext/, forecast2/, acled/ext/ ...). Run from the code/ directory."""
import os, pandas as pd
MAP = {"basic_results": "results", "basic_extra": "results_extra", "basic_forecast": "forecast", "tuning": "tune",
       "ext_results": "results_ext", "ext_forecast": "forecast2", "acled_results": "acled/results", "acled_recal": "acled/recal",
       "acled_forecast": "acled/forecast", "acled_ext": "acled/ext", "acled_ext_forecast": "acled/forecast2",
       "acled_online": "acled/online", "acled_monthly": "acled/monthly", "pac_ci": "results_pac",
       "learners_new": "results_new", "acs_ext": "acs/ext", "acs_forecast2": "acs/forecast2", "acled_pac": "acled/pac"}
for k, d in MAP.items():
    x = pd.read_csv(f"../results/{k}.csv.gz"); os.makedirs(d, exist_ok=True)
    for f, g in x.groupby("_file"):
        g.drop(columns="_file").to_csv(os.path.join(d, f), index=False)
    print(k, "->", d)
import shutil
os.makedirs("acs", exist_ok=True)
if os.path.exists("../data/acs_income.csv.gz") and not os.path.exists("acs/acs_income.csv.gz"):
    shutil.copy("../data/acs_income.csv.gz", "acs/acs_income.csv.gz")
if os.path.isdir("../proba_new"):
    os.makedirs("proba_new", exist_ok=True)
    for f in os.listdir("../proba_new"):
        if not os.path.exists(os.path.join("proba_new", f)):
            os.symlink(os.path.abspath(os.path.join("../proba_new", f)), os.path.join("proba_new", f))
os.makedirs("proba", exist_ok=True)
for f in os.listdir("../proba"):
    if not os.path.exists(os.path.join("proba", f)):
        os.symlink(os.path.abspath(os.path.join("../proba", f)), os.path.join("proba", f))
