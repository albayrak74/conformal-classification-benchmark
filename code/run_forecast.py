"""Label-free coverage forecasting and recalibration on OpenML-CC18 (same splits and shift scenarios as run_cp.py).
Usage: python run_forecast.py <task_id> ; writes forecast/<task_id>.csv"""
import sys, os, warnings, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from run_cp import load, models, prep, full_proba, label_shift_idx, SEEDS, ALPHAS
from forecast import evaluate
warnings.filterwarnings("ignore")
tid = int(sys.argv[1]); name, X, y, cat, num = load(tid); K = int(y.max() + 1); rows = []
for seed in SEEDS:
    rng = np.random.default_rng(seed)
    Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=seed)
    Xc, Xt, yc, yt = train_test_split(Xtmp, ytmp, test_size=0.5, stratify=ytmp, random_state=seed)
    pz = prep(cat, num, True).fit(Xtr)
    Ztr, Zt = np.asarray(pz.transform(Xtr), float), np.asarray(pz.transform(Xt), float)
    u = np.linalg.svd(Ztr - Ztr.mean(0), full_matrices=False)[2][0]
    proj = (Zt - Ztr.mean(0)) @ u; far = np.abs(proj) >= np.quantile(np.abs(proj), 0.75)
    for mname, mdl in models(cat, num, seed).items():
        mdl.fit(Xtr, ytr); Pc, Pt = full_proba(mdl, Xc, K), full_proba(mdl, Xt, K)
        hard = Pt.max(1) <= np.median(Pt.max(1))
        for alpha in ALPHAS:
            idx = label_shift_idx(yt, K, rng, conc=1.0)
            for sc, ii in [("exchangeable", np.arange(len(yt))), ("label_shift", idx), ("feature_tail", np.where(far)[0]),
                           ("hard_subpop", np.where(hard)[0])]:
                for r in evaluate(Pc, yc, Pt[ii], yt[ii], alpha, K, rng):
                    rows.append(dict(task=tid, dataset=name, K=K, seed=seed, model=mname, alpha=alpha, scenario=sc,
                                     acc=(Pt[ii].argmax(1) == yt[ii]).mean(), **r))
os.makedirs("forecast", exist_ok=True); pd.DataFrame(rows).to_csv(f"forecast/{tid}.csv", index=False); print(tid, name, flush=True)
