"""Robustness check by learner (second revision): summary table for the main text (ms/tabs/t_learn.md),
full table for Online Resource 3 (ms/supp_tabs/s_learn.md) and numbers (tables_ext/learners_v3.json)."""
import glob, json, os, numpy as np, pandas as pd
from scipy.stats import friedmanchisquare
MS = os.environ.get("MS_OUT", "/home/claude/A2/ms")
os.makedirs(f"{MS}/tabs", exist_ok=True); os.makedirs(f"{MS}/supp_tabs", exist_ok=True)
TIDS = open("tids.txt").read().split()
E = pd.concat([pd.read_csv(f"results_ext/{t}.csv") for t in TIDS])
parts = [E[E.method.isin(["LAC", "Mondrian-LAC", "APS", "RAPS", "Mondrian-APS", "SAPS", "RC3P", "CCP", "ERAPS", "TS-APS", "ConfTS-APS", "W-LAC(BBSE)", "W-LAC(EM)"])]]
for f in sorted(glob.glob("results_new/*.csv.gz")):
    parts.append(pd.read_csv(f))
D = pd.concat(parts)
B = D.groupby(["task", "model", "alpha", "scenario", "method"], as_index=False)[["coverage", "size", "singleton", "worst_class_cov", "acc"]].mean()
ORDER = ["LR", "RF", "HGB", "MLP", "XGB", "LGBM", "CAT", "TABPFN"]
LNAME = {"LR": "LR", "RF": "RF", "HGB": "HGB", "MLP": "MLP", "XGB": "XGBoost", "LGBM": "LightGBM", "CAT": "CatBoost", "TABPFN": "TabPFN*"}
SETS = ["LAC", "Mondrian-LAC", "APS", "RAPS", "Mondrian-APS", "SAPS", "RC3P", "CCP", "ERAPS", "TS-APS", "ConfTS-APS"]
tp = set(B[B.model == "TABPFN"].task)
N = {}; rows = []; srows = []
for L in [l for l in ORDER if l in set(B.model)]:
    b = B[(B.model == L) & (B.alpha == 0.1)]
    piv = lambda sc, col: b[b.scenario == sc].pivot_table(index="task", columns="method", values=col)
    s, w, c = piv("exchangeable", "size"), piv("exchangeable", "worst_class_cov"), piv("exchangeable", "coverage")
    ls, hd = piv("label_shift", "coverage"), piv("hard_subpop", "coverage")
    acc = b[(b.scenario == "exchangeable") & (b.method == "LAC")].acc.mean()
    rk_s = s[SETS].rank(axis=1).mean(); rk_w = w[SETS].rank(axis=1, ascending=False).mean()
    fr = friedmanchisquare(*[s[m] for m in SETS])
    n = dict(acc=acc, ntasks=len(s), lac_smallest=float((s[SETS].idxmin(axis=1) == "LAC").mean()),
             size_rank=rk_s.round(3).to_dict(), wcc_rank=rk_w.round(3).to_dict(), best_wcc=rk_w.idxmin(), friedman_size_chi2=float(fr.statistic),
             rel={m: float((s[m] / s.LAC).median()) for m in SETS}, wcc={m: float(w[m].mean()) for m in SETS},
             ls={m: float(ls[m].mean()) for m in SETS + ["W-LAC(EM)"]}, hard={m: float(hd[m].mean()) for m in SETS},
             hard_below={m: float((hd[m] < 0.85).mean()) for m in SETS}, cov={m: float(c[m].mean()) for m in SETS},
             saps_vs_aps=float((s.SAPS < s.APS).mean()))
    N[L] = n
    rows.append([LNAME[L], f"{acc:.3f}", f"{n['rel']['APS']:.3f}", f"{n['rel']['SAPS']:.3f}",
                 f"{n['wcc']['LAC']:.3f}", f"{n['wcc']['Mondrian-LAC']:.3f}", f"{n['ls']['LAC']:.3f}", f"{n['ls']['Mondrian-LAC']:.3f}",
                 f"{n['ls']['W-LAC(EM)']:.3f}", f"{n['hard']['LAC']:.3f}", f"{n['hard']['APS']:.3f}"])
    for m in SETS:
        srows.append([LNAME[L], {"ConfTS-APS": "ST-APS"}.get(m, m), f"{n['cov'][m]:.3f}", f"{n['rel'][m]:.3f}", f"{n['wcc'][m]:.3f}",
                      f"{n['ls'][m]:.3f}", f"{n['hard'][m]:.3f}", f"{100 * n['hard_below'][m]:.0f}%", f"{n['size_rank'][m]:.2f}"])
H = ["Learner", "Acc.", "Size APS / LAC", "Size SAPS / LAC", "WCC LAC", "WCC M-LAC",
     "LS LAC", "LS M-LAC", "LS W-LAC (EM)", "LC LAC", "LC APS"]
md = lambda h, r: "| " + " | ".join(h) + " |\n|:--|" + "|".join([":-:"] * (len(h) - 1)) + "|\n" + "\n".join("| " + " | ".join(x) + " |" for x in r) + "\n"
open(f"{MS}/tabs/t_learn.md", "w").write(md(H, rows))
open(f"{MS}/supp_tabs/s_learn.md", "w").write(md(["Learner", "Procedure", "Coverage", "Relative size", "Worst-class coverage",
                                                  "Coverage, label shift", "Coverage, low-confidence", "Low-conf. blocks below 0.85", "Mean size rank"], srows))
# TabPFN against the other learners on the same tasks and partitions
if "TABPFN" in set(B.model):
    sub = D[D.task.isin(tp) & D.seed.isin([0, 1, 2]) & (D.alpha == 0.1) & (D.scenario == "exchangeable") & (D.method == "LAC")]
    N["tabpfn_subset_acc"] = sub.groupby("model").acc.mean().round(4).to_dict()
    N["tabpfn_subset_size"] = sub.groupby("model")["size"].mean().round(4).to_dict()
    N["tabpfn_tasks"] = sorted(int(t) for t in tp)
json.dump(N, open("tables_ext/learners_v3.json", "w"), indent=1, default=float)
for L in N:
    if L.startswith("tabpfn"): print(L, N[L]); continue
    n = N[L]; print(L, n["ntasks"], round(n["acc"], 3), "LAC smallest", round(n["lac_smallest"], 2), "best wcc", n["best_wcc"],
                    "rank LAC", n["size_rank"]["LAC"], "SAPS<APS", round(n["saps_vs_aps"], 2))
