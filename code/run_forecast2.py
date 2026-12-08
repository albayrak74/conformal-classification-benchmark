"""Extended label-free monitoring on the stored probabilities (same scenarios as run_forecast.py,
new label-shift draws shared with run_extended.py).
Usage: python run_forecast2.py <task_id> ; writes forecast2/<task_id>.csv"""
import sys, os, warnings, numpy as np, pandas as pd
from run_cp import label_shift_idx, SEEDS, ALPHAS
from forecast2 import evaluate2
warnings.filterwarnings("ignore")
MODELS = ["LR", "RF", "HGB", "MLP"]
tid = int(sys.argv[1]); z = np.load(f"proba/{tid}.npz", allow_pickle=True)
name, K = str(z["name"]), int(z["K"]); rows = []
for seed in SEEDS:
    yc, yt, far = z[f"s{seed}_yc"], z[f"s{seed}_yt"], z[f"s{seed}_far"]
    for mi, m in enumerate(MODELS):
        if f"s{seed}_{m}_Pc" not in z: continue
        Pc, Pt = z[f"s{seed}_{m}_Pc"].astype(float), z[f"s{seed}_{m}_Pt"].astype(float)
        for alpha in ALPHAS:
            rng = np.random.default_rng([tid, seed, mi, int(alpha * 100)])
            idx = label_shift_idx(yt, K, rng, conc=1.0)
            for sc, ii in [("exchangeable", np.arange(len(yt))), ("label_shift", idx), ("feature_tail", np.where(far)[0])]:
                for r in evaluate2(Pc, yc, Pt[ii], yt[ii], alpha, K, np.random.default_rng([tid, seed, mi, int(alpha*100), 7])):
                    rows.append(dict(task=tid, dataset=name, K=K, seed=seed, model=m, alpha=alpha, scenario=sc,
                                     acc=(Pt[ii].argmax(1) == yt[ii]).mean(), **r))
os.makedirs("forecast2", exist_ok=True); pd.DataFrame(rows).to_csv(f"forecast2/{tid}.csv", index=False); print(tid, name, flush=True)
