"""Label-free coverage forecasting and recalibration on the ACLED real-shift designs (same draws as run_acled.py).
Usage: python run_forecast_acled.py <seed> ; writes acled/forecast/seed<seed>.csv"""
import sys, os, warnings, numpy as np, pandas as pd
from run_cp import models, full_proba
from run_acled import load, samp, NUM, CAT, CLASSES, NTR, NCAL, NTEST, ALPHAS, GEO
from forecast import evaluate
warnings.filterwarnings("ignore")
seed = int(sys.argv[1]); d = load(); K = len(CLASSES); rng = np.random.default_rng(seed); rows = []
early = d[d.year <= 2023]; designs = []
tr = samp(early, NTR + NCAL + NTEST, rng)
designs.append((tr.iloc[:NTR], tr.iloc[NTR:NTR + NCAL], {"in-distribution": tr.iloc[NTR + NCAL:],
               "2024": samp(d[d.year == 2024], NTEST, rng), "2025": samp(d[d.year == 2025], NTEST, rng)}))
for g, regs in GEO.items():
    s = samp(d[~d.region.isin(regs)], NTR + NCAL, rng)
    designs.append((s.iloc[:NTR], s.iloc[NTR:], {g: samp(d[d.region.isin(regs)], NTEST, rng)}))
rng2 = np.random.default_rng(1000 + seed)
for Tr, Ca, tests in designs:
    for mname, mdl in models(CAT, NUM, seed).items():
        mdl.fit(Tr[NUM + CAT], Tr.y.values); Pc = full_proba(mdl, Ca[NUM + CAT], K)
        for tname, Te in tests.items():
            Pt = full_proba(mdl, Te[NUM + CAT], K)
            for alpha in ALPHAS:
                for r in evaluate(Pc, Ca.y.values, Pt, Te.y.values, alpha, K, rng2):
                    rows.append(dict(seed=seed, model=mname, test=tname, alpha=alpha, acc=(Pt.argmax(1) == Te.y.values).mean(), **r))
os.makedirs("acled/forecast", exist_ok=True); pd.DataFrame(rows).to_csv(f"acled/forecast/seed{seed}.csv", index=False); print(seed, flush=True)
