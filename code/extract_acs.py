"""Build the ACS Income case-study file (folktables ACSIncome definition, Ding et al. 2021) from the
ACS PUMS 1-year person files: California 2018 (source), California 2021-2023 (temporal shift) and
Texas, New York, Florida and Puerto Rico 2018 (geographic shift). Reads one state at a time with only
the needed columns. Usage: python extract_acs.py ; writes acs/acs_income.csv.gz"""
import os, gc, pandas as pd
from folktables import ACSDataSource, ACSIncome
COLS = ["AGEP", "COW", "SCHL", "MAR", "OCCP", "POBP", "RELP", "WKHP", "SEX", "RAC1P", "PINCP", "ST", "PWGTP", "RELSHIPP"]
JOBS = [("2018", "CA"), ("2018", "TX"), ("2018", "NY"), ("2018", "FL"), ("2018", "PR"),
        ("2021", "CA"), ("2022", "CA"), ("2023", "CA")]
# RELSHIPP (2019+) -> RELP (2018) codes; both opposite- and same-sex spouses/partners map to one code
RELMAP = {20: 0, 21: 1, 23: 1, 22: 13, 24: 13, 25: 2, 26: 3, 27: 4, 28: 5, 29: 6, 30: 7, 31: 8, 32: 9,
          33: 10, 34: 12, 35: 14, 36: 15, 37: 16, 38: 17}
os.makedirs("acs", exist_ok=True); parts = []
for yr, st in JOBS:
    src = ACSDataSource(survey_year=yr, horizon="1-Year", survey="person", root_dir="acs_raw")
    d = src.get_data(states=[st], download=True)
    d = d[[c for c in COLS if c in d.columns]].copy(); gc.collect()
    if "RELP" not in d.columns:  # from 2019 on, RELP was replaced by RELSHIPP with new codes
        d["RELP"] = d.pop("RELSHIPP").map(RELMAP)
    X, y, _ = ACSIncome.df_to_pandas(d)
    X = X.astype("float32"); X["y"] = y.iloc[:, 0].astype(int).values; X["year"] = int(yr); X["state"] = st
    parts.append(X); print(yr, st, len(X), round(X.y.mean(), 3), flush=True)
    del d; gc.collect()
pd.concat(parts, ignore_index=True).to_csv("acs/acs_income.csv.gz", index=False)
