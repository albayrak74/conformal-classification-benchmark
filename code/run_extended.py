"""Extended comparison on the stored probabilities (proba/<tid>.npz from cache_proba.py).
All constructions of extended.py are evaluated on identical test samples in the four scenarios.
Usage: python run_extended.py <task_id> ; writes results_ext/<task_id>.csv
"""
import sys, os, time, warnings
import numpy as np, pandas as pd
from run_cp import evaluate_sets, label_shift_idx, ALPHAS, SEEDS
from run_extra import weighted_lac
from extended import extended_methods
warnings.filterwarnings("ignore")
MODELS = ["LR", "RF", "HGB", "MLP"]


def run(tid):
    z = np.load(f"proba/{tid}.npz", allow_pickle=True)
    name, K = str(z["name"]), int(z["K"]); rows = []
    for seed in SEEDS:
        yc, yt, far = z[f"s{seed}_yc"], z[f"s{seed}_yt"], z[f"s{seed}_far"]
        for mi, m in enumerate(MODELS):
            if f"s{seed}_{m}_Pc" not in z: continue
            Pc, Pt = z[f"s{seed}_{m}_Pc"].astype(float), z[f"s{seed}_{m}_Pt"].astype(float)
            hard = Pt.max(1) <= np.median(Pt.max(1))
            for alpha in ALPHAS:
                rng = np.random.default_rng([tid, seed, mi, int(alpha * 100)])
                idx = label_shift_idx(yt, K, rng, conc=1.0)
                for scen, ii in [("exchangeable", np.arange(len(yt))), ("label_shift", idx),
                                 ("feature_tail", np.where(far)[0]), ("hard_subpop", np.where(hard)[0])]:
                    t0 = time.time()
                    sets = extended_methods(Pc, yc, Pt[ii], alpha, K, rng, shift_remedies=True)
                    if scen == "label_shift":
                        p = np.bincount(yc, minlength=K) / len(yc)
                        qt = np.bincount(yt[ii], minlength=K) / len(ii)
                        sets["W-LAC(oracle)"] = weighted_lac(Pc, yc, Pt[ii], alpha, qt / np.clip(p, 1e-12, None))
                    for meth, C in sets.items():
                        r = evaluate_sets(C, yt[ii], K)
                        rows.append(dict(task=tid, dataset=name, K=K, seed=seed, model=m, alpha=alpha,
                                         method=meth, scenario=scen,
                                         acc=(Pt[ii].argmax(1) == yt[ii]).mean(), **r))
    os.makedirs("results_ext", exist_ok=True)
    pd.DataFrame(rows).to_csv(f"results_ext/{tid}.csv", index=False)
    return name


if __name__ == "__main__":
    tid = int(sys.argv[1]); t0 = time.time()
    print(tid, run(tid), f"{time.time()-t0:.0f}s", flush=True)
