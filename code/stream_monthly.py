"""Monthly coverage of static and online conformal predictors on the 2024-2025 ACLED stream
(same draws, models and stream as run_acled_ext.py) for Fig. 10.
Usage: python stream_monthly.py <seed> ; writes acled/monthly/seed<seed>.csv"""
import sys, os, warnings
import numpy as np, pandas as pd
from run_cp import models, full_proba, aps_all, qhat
from run_acled import load, samp, NUM, CAT, CLASSES, NTR, NCAL, NTEST
import online_cp as oc
warnings.filterwarnings("ignore")
seed = int(sys.argv[1]); d = load(); K = len(CLASSES); rng = np.random.default_rng(seed)
early = d[d.year <= 2023]
tr = samp(early, NTR + NCAL + NTEST, rng)
Tr, Ca = tr.iloc[:NTR], tr.iloc[NTR:NTR + NCAL]; yc = Ca.y.values
srng = np.random.default_rng(5000 + seed); late = d[d.year >= 2024]
stream = late.iloc[np.sort(srng.choice(len(late), 12000, replace=False))]
stream = stream.assign(_t=pd.to_datetime(stream.event_date)).sort_values("_t", kind="stable")
month = stream._t.dt.to_period("M").astype(str).values; ys = stream.y.values
rows = []
for mi, (mname, mdl) in enumerate(models(CAT, NUM, seed).items()):
    mdl.fit(Tr[NUM + CAT], Tr.y.values); Pc = full_proba(mdl, Ca[NUM + CAT], K); Ps = full_proba(mdl, stream[NUM + CAT], K)
    sc = 1 - Pc[np.arange(len(yc)), yc]; Sall = 1 - Ps; Strue = Sall[np.arange(len(ys)), ys]
    alpha = 0.10; q0 = qhat(sc, alpha)
    cal_perm = sc[np.random.default_rng(seed).permutation(len(sc))]
    qs = {"STATIC": np.full(len(ys), q0), "ACI": oc.run_aci(Strue, sc, alpha), "PID": oc.run_pid(Strue, q0, alpha),
          "Decay-QT": oc.run_decay(Strue, q0, alpha), "SAOCP": oc.run_saocp(Strue, cal_perm, alpha)}
    for meth, q in qs.items():
        C = Sall <= q[:, None]; cov = C[np.arange(len(ys)), ys]
        g = pd.DataFrame(dict(month=month, cov=cov, size=C.sum(1))).groupby("month").mean().reset_index()
        for _, r in g.iterrows():
            rows.append(dict(seed=seed, model=mname, method=meth, month=r.month, coverage=r["cov"], size=r["size"]))
os.makedirs("acled/monthly", exist_ok=True); pd.DataFrame(rows).to_csv(f"acled/monthly/seed{seed}.csv", index=False)
print(seed, flush=True)
