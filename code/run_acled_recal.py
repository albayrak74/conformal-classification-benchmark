"""Recalibration check for the ACLED temporal shift: models fitted on 2022-2023 events, tested on 2025 events,
calibrated either on 2022-2023 events (stale) or on 4 000 labelled 2024 events (recent). Usage: python run_acled_recal.py <seed>"""
import sys, os, numpy as np, pandas as pd, warnings
from run_cp import models, full_proba, methods, evaluate_sets
from run_extra import mondrian_aps, bbse_weights, weighted_lac
from run_acled import load, samp, NUM, CAT, CLASSES, NTR, NCAL, NTEST, ALPHAS
warnings.filterwarnings("ignore")
seed = int(sys.argv[1]); rng = np.random.default_rng(100 + seed); d = load(); K = len(CLASSES); rows = []
tr = samp(d[d.year <= 2023], NTR + NCAL, rng); Tr, Ca_old = tr.iloc[:NTR], tr.iloc[NTR:]
Ca_new = samp(d[d.year == 2024], NCAL, rng); Te = samp(d[d.year == 2025], NTEST, rng)
Xt, yt = Te[NUM + CAT], Te.y.values
for mname, mdl in models(CAT, NUM, seed).items():
    mdl.fit(Tr[NUM + CAT], Tr.y.values); Pt = full_proba(mdl, Xt, K)
    for cname, Ca in [("2022-2023", Ca_old), ("2024", Ca_new)]:
        Pc, yc = full_proba(mdl, Ca[NUM + CAT], K), Ca.y.values
        Uc, Ut = rng.random(len(yc)), rng.random(len(yt))
        for alpha in ALPHAS:
            sets = methods(Pc, yc, Pt, alpha, K, rng)
            sets["Mondrian-APS"] = mondrian_aps(Pc, yc, Pt, alpha, K, Uc, Ut)
            sets["LS-weighted LAC (BBSE)"] = weighted_lac(Pc, yc, Pt, alpha, bbse_weights(Pc, yc, Pt, K))
            for meth, C in sets.items():
                r = evaluate_sets(C, yt, K); cov = C[np.arange(len(yt)), yt]; r["drone_cov"] = cov[yt == 0].mean()
                rows.append(dict(seed=seed, model=mname, calib=cname, alpha=alpha, method=meth, **r))
os.makedirs("acled/recal", exist_ok=True); pd.DataFrame(rows).to_csv(f"acled/recal/seed{seed}.csv", index=False)
