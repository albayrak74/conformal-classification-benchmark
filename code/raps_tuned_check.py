"""Side check for the revision: RAPS with its penalty tuned on the same 30% tuning part that
SAPS, ERAPS and ST-APS use (lambda from {0.001, 0.01, 0.1, 0.2, 0.5} to minimise the mean set size;
k_reg = (1 - alpha) quantile of the true-label rank on the tuning part, as in Angelopoulos et al., 2021),
compared with fixed RAPS (lambda = 0.01, k_reg = 1), APS and SAPS on the stored probabilities.
Usage: python raps_tuned_check.py ; writes tables_ext/raps_tuned_check.csv.gz (per run) and
tables_ext/raps_tuned_summary.csv (means over the 204 task-learner blocks)"""
import numpy as np, pandas as pd, warnings
from run_cp import aps_all, qhat, evaluate_sets, ALPHAS, SEEDS
from extended import saps, split_tune
warnings.filterwarnings("ignore")
MODELS = ["LR", "RF", "HGB", "MLP"]; LAMS = (0.001, 0.01, 0.1, 0.2, 0.5)


def raps_tuned(Pc, yc, Pt, alpha, rng, Uc, Ut):
    it, ic = split_tune(len(yc), rng)
    rk = (Pc[it] > Pc[it][np.arange(len(it)), yc[it]][:, None]).sum(1) + 1
    kreg = int(np.quantile(rk, 1 - alpha, method="higher"))
    best, bl = np.inf, LAMS[0]
    for lam in LAMS:
        q = qhat(aps_all(Pc[ic], Uc[ic], lam, kreg)[np.arange(len(ic)), yc[ic]], alpha)
        sz = (aps_all(Pc[it], Uc[it], lam, kreg) <= q).sum(1).mean()
        if sz < best: best, bl = sz, lam
    q = qhat(aps_all(Pc[ic], Uc[ic], bl, kreg)[np.arange(len(ic)), yc[ic]], alpha)
    return aps_all(Pt, Ut, bl, kreg) <= q


rows = []
for tid in [int(x) for x in open("tids.txt").read().split()]:
    z = np.load(f"proba/{tid}.npz", allow_pickle=True); K = int(z["K"])
    for seed in SEEDS:
        yc, yt = z[f"s{seed}_yc"], z[f"s{seed}_yt"]
        for mi, m in enumerate(MODELS):
            if f"s{seed}_{m}_Pc" not in z: continue
            Pc, Pt = z[f"s{seed}_{m}_Pc"].astype(float), z[f"s{seed}_{m}_Pt"].astype(float)
            hard = np.where(Pt.max(1) <= np.median(Pt.max(1)))[0]
            for alpha in ALPHAS:
                for scen, ii in [("exchangeable", np.arange(len(yt))), ("hard_subpop", hard)]:
                    rng = np.random.default_rng([tid, seed, mi, int(alpha * 100), 7])
                    Uc, Ut = rng.random(len(yc)), rng.random(len(ii))
                    sets = {"APS": aps_all(Pt[ii], Ut) <= qhat(aps_all(Pc, Uc)[np.arange(len(yc)), yc], alpha),
                            "RAPS": aps_all(Pt[ii], Ut, 0.01, 1) <= qhat(aps_all(Pc, Uc, 0.01, 1)[np.arange(len(yc)), yc], alpha),
                            "RAPS-tuned": raps_tuned(Pc, yc, Pt[ii], alpha, np.random.default_rng([tid, seed, mi, 1]), Uc, Ut),
                            "SAPS": saps(Pc, yc, Pt[ii], alpha, np.random.default_rng([tid, seed, mi, 1]), Uc, Ut)}
                    for meth, C in sets.items():
                        rows.append(dict(task=tid, K=K, seed=seed, model=m, alpha=alpha, method=meth, scenario=scen, **evaluate_sets(C, yt[ii], K)))
import os
os.makedirs("tables_ext", exist_ok=True)
d = pd.DataFrame(rows); d.to_csv("tables_ext/raps_tuned_check.csv.gz", index=False)
g = d.groupby(["task", "model", "alpha", "scenario", "method"])[["coverage", "size", "singleton", "worst_class_cov"]].mean().reset_index()
out = []
for a in ALPHAS:
    e = g[(g.alpha == a) & (g.scenario == "exchangeable")]
    s = e.pivot_table(index=["task", "model"], columns="method", values="size")
    h = g[(g.alpha == a) & (g.scenario == "hard_subpop")].pivot_table(index=["task", "model"], columns="method", values="coverage")
    for m in ["APS", "RAPS", "RAPS-tuned", "SAPS"]:
        x = e[e.method == m]
        out.append(dict(alpha=a, method=m, coverage=x.coverage.mean(), size=x["size"].mean(),
                        median_size_ratio_to_APS=float(np.median(s[m] / s.APS)), singleton=x.singleton.mean(),
                        worst_class_cov=x.worst_class_cov.mean(), low_confidence_cov=h[m].mean(),
                        low_confidence_blocks_below=float((h[m] < 1 - a - 0.05).mean()),
                        share_blocks_SAPS_smaller=float((s.SAPS < s[m]).mean()) if m != "SAPS" else np.nan))
T = pd.DataFrame(out).round(4); T.to_csv("tables_ext/raps_tuned_summary.csv", index=False)
print(T.to_string(index=False))
