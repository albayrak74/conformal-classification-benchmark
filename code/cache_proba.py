"""Fit the four learners once per task and seed (same splits as run_cp.py) and store the
calibration/test class-probability matrices, so that every set construction, shift remedy
and monitoring method of the extended comparison runs post hoc on identical predictions.
Usage: python cache_proba.py <task_id> ; writes proba/<task_id>.npz
"""
import sys, os, time, warnings
import numpy as np
from sklearn.model_selection import train_test_split
from run_cp import load, models, full_proba, prep, SEEDS
warnings.filterwarnings("ignore")


def run(tid):
    name, X, y, catcols, numcols = load(tid)
    K = int(y.max() + 1)
    out = dict(name=name, K=K, n=len(y))
    for seed in SEEDS:
        Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=seed)
        Xc, Xt, yc, yt = train_test_split(Xtmp, ytmp, test_size=0.5, stratify=ytmp, random_state=seed)
        pz = prep(catcols, numcols, True).fit(Xtr)
        Ztr, Zt = np.asarray(pz.transform(Xtr), float), np.asarray(pz.transform(Xt), float)
        Zc = np.asarray(pz.transform(Xc), float)
        u = np.linalg.svd(Ztr - Ztr.mean(0), full_matrices=False)[2][0]
        proj = (Zt - Ztr.mean(0)) @ u
        out[f"s{seed}_far"] = np.abs(proj) >= np.quantile(np.abs(proj), 0.75)
        out[f"s{seed}_yc"], out[f"s{seed}_yt"] = yc, yt
        # first principal coordinates (for feature-group conditional baselines)
        out[f"s{seed}_pcc"] = ((Zc - Ztr.mean(0)) @ u).astype(np.float32)
        out[f"s{seed}_pct"] = proj.astype(np.float32)
        for mname, mdl in models(catcols, numcols, seed).items():
            t0 = time.time()
            try:
                mdl.fit(Xtr, ytr)
            except Exception as e:
                print(name, mname, "fit failed", e, flush=True); continue
            out[f"s{seed}_{mname}_Pc"] = full_proba(mdl, Xc, K).astype(np.float32)
            out[f"s{seed}_{mname}_Pt"] = full_proba(mdl, Xt, K).astype(np.float32)
            out[f"s{seed}_{mname}_fit"] = time.time() - t0
    np.savez_compressed(f"proba/{tid}.npz", **out)
    return name


if __name__ == "__main__":
    os.makedirs("proba", exist_ok=True)
    tid = int(sys.argv[1]); t0 = time.time()
    print(tid, run(tid), f"{time.time()-t0:.0f}s", flush=True)
