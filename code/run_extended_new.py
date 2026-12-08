"""Extended comparison for the current learners of cache_proba_new.py (XGBoost, LightGBM, CatBoost, TabPFN):
all set constructions and the BBSE- and EM-weighted remedies in the four scenarios, with the same
feature-tail mask as the main runs. Usage: python run_extended_new.py <learner> ;
writes results_new/<learner>.csv.gz"""
import sys, os, glob, numpy as np, pandas as pd, warnings
from run_cp import evaluate_sets, label_shift_idx, ALPHAS, SEEDS
from run_extra import weighted_lac, bbse_weights
from extended import extended_methods, em_priors
warnings.filterwarnings("ignore")
OFFSET = {"XGB": 4, "LGBM": 5, "CAT": 6, "TABPFN": 7}


def run(L):
    rows = []; mi = OFFSET[L]
    tids = [int(x) for x in open("tids.txt").read().split()]
    if L in ("CAT", "TABPFN"):  # slower on CPU: the 18 tasks with at most 2000 instances (TabPFN: the 17 of them with at most 500 features)
        tids = tids[:18]
    for tid in tids:
        f = f"proba_new/{tid}_{L}.npz"
        if not os.path.exists(f): print("missing", f, flush=True); continue
        z = np.load(f, allow_pickle=True); zb = np.load(f"proba/{tid}.npz", allow_pickle=True); K = int(z["K"])
        for seed in SEEDS:
            if f"s{seed}_Pc" not in z: continue
            yc, yt, far = z[f"s{seed}_yc"], z[f"s{seed}_yt"], zb[f"s{seed}_far"]
            assert (yc == zb[f"s{seed}_yc"]).all() and (yt == zb[f"s{seed}_yt"]).all()
            Pc, Pt = z[f"s{seed}_Pc"].astype(float), z[f"s{seed}_Pt"].astype(float)
            hard = Pt.max(1) <= np.median(Pt.max(1))
            for alpha in ALPHAS:
                rng = np.random.default_rng([tid, seed, mi, int(alpha * 100)])
                idx = label_shift_idx(yt, K, rng, conc=1.0)
                for scen, ii in [("exchangeable", np.arange(len(yt))), ("label_shift", idx),
                                 ("feature_tail", np.where(far)[0]), ("hard_subpop", np.where(hard)[0])]:
                    sets = extended_methods(Pc, yc, Pt[ii], alpha, K, rng, shift_remedies=False)
                    sets["W-LAC(BBSE)"] = weighted_lac(Pc, yc, Pt[ii], alpha, bbse_weights(Pc, yc, Pt[ii], K))
                    sets["W-LAC(EM)"] = weighted_lac(Pc, yc, Pt[ii], alpha, em_priors(Pc, yc, Pt[ii], K))
                    for meth, C in sets.items():
                        rows.append(dict(task=tid, K=K, seed=seed, model=L, alpha=alpha, method=meth, scenario=scen,
                                         acc=(Pt[ii].argmax(1) == yt[ii]).mean(), **evaluate_sets(C, yt[ii], K)))
        print(L, tid, flush=True)
    os.makedirs("results_new", exist_ok=True)
    pd.DataFrame(rows).to_csv(f"results_new/{L}.csv.gz", index=False)


if __name__ == "__main__":
    run(sys.argv[1])
