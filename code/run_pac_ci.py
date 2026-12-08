"""PAC label-shift sets of Si et al. (2024) (pac_ci.py) on the stored probabilities, for the
exchangeable and label-shift scenarios, with the same label-shift samples as run_extended.py.
Usage: python run_pac_ci.py ; writes results_pac/pac_ci.csv.gz"""
import os, numpy as np, pandas as pd, warnings
from run_cp import label_shift_idx, evaluate_sets, ALPHAS, SEEDS
from pac_ci import pac_ci_lac
warnings.filterwarnings("ignore")
MODELS = ["LR", "RF", "HGB", "MLP"]; rows = []
for tid in [int(x) for x in open("tids.txt").read().split()]:
    z = np.load(f"proba/{tid}.npz", allow_pickle=True); K = int(z["K"])
    for seed in SEEDS:
        yc, yt = z[f"s{seed}_yc"], z[f"s{seed}_yt"]
        for mi, m in enumerate(MODELS):
            if f"s{seed}_{m}_Pc" not in z: continue
            Pc, Pt = z[f"s{seed}_{m}_Pc"].astype(float), z[f"s{seed}_{m}_Pt"].astype(float)
            for alpha in ALPHAS:
                idx = label_shift_idx(yt, K, np.random.default_rng([tid, seed, mi, int(alpha * 100)]))
                for scen, ii in [("exchangeable", np.arange(len(yt))), ("label_shift", idx)]:
                    for solver, name in [("ige", "W-LAC(PAC-CI)"), ("lp", "W-LAC(PAC-CI-LP)")]:
                        C, fb = pac_ci_lac(Pc, yc, Pt[ii], alpha, K, np.random.default_rng([tid, seed, mi, int(alpha * 100), 11]), solver=solver)
                        r = evaluate_sets(C, yt[ii], K)
                        rows.append(dict(task=tid, K=K, seed=seed, model=m, alpha=alpha, method=name, scenario=scen,
                                         full_set=float((C.sum(1) == K).mean()), fallback=fb, **r))
    print(tid, flush=True)
os.makedirs("results_pac", exist_ok=True)
pd.DataFrame(rows).to_csv("results_pac/pac_ci.csv.gz", index=False)
