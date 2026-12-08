import glob, json, numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

main = pd.concat([pd.read_csv(f) for f in glob.glob("results/*.csv")], ignore_index=True)
ext = pd.concat([pd.read_csv(f) for f in glob.glob("results_extra/*.csv")], ignore_index=True)
tasks = sorted(set(ext.task))
main = main[main.task.isin(tasks)]
out = {"n_tasks_extra": len(tasks)}

# ---------- label shift remedies (paired, alpha=0.10) ----------
ls = ext[(ext.scenario == "label_shift_pair")].groupby(["alpha", "task", "model", "method"]).agg(
    coverage=("coverage", "mean"), size=("size", "mean"), wcc=("worst_class_cov", "mean")).reset_index()
for a in [0.1, 0.05]:
    s = ls[ls.alpha == a]
    out[f"ls_cov_{a}"] = s.groupby("method").coverage.mean().round(4).to_dict()
    out[f"ls_size_{a}"] = s.groupby("method")["size"].mean().round(3).to_dict()
    out[f"ls_below85_{a}"] = s.groupby("method").apply(lambda d: float((d.coverage < 1 - a - 0.05).mean())).round(3).to_dict()
    p = s.pivot_table(index=["task", "model"], columns="method", values="coverage")
    for m in ["LS-weighted LAC (BBSE)", "Mondrian-LAC", "Mondrian-APS"]:
        w = stats.wilcoxon(p[m], p["LAC"]); out[f"ls_{a}_{m}_vs_LAC"] = dict(p=float(w.pvalue), med=float((p[m] - p["LAC"]).median()))
    ps = s.pivot_table(index=["task", "model"], columns="method", values="size")
    out[f"ls_{a}_size_ratio_BBSE_vs_Mondrian"] = float((ps["LS-weighted LAC (BBSE)"] / ps["Mondrian-LAC"]).median())
ls.to_csv("tab_ls_remedy.csv", index=False)

# ---------- Mondrian-APS in all scenarios (alpha 0.10) ----------
ma = ext[(ext.method == "Mondrian-APS") & (ext.scenario.isin(["exchangeable", "feature_tail", "hard_subpop"]))]
ma = ma.groupby(["alpha", "scenario", "task", "model"]).agg(coverage=("coverage", "mean"), size=("size", "mean"),
                                                         wcc=("worst_class_cov", "mean")).reset_index()
mm = main[main.scenario.isin(["exchangeable", "feature_tail", "hard_subpop"])].groupby(
    ["alpha", "scenario", "task", "model", "method"]).agg(coverage=("coverage", "mean"), size=("size", "mean"),
                                                        wcc=("worst_class_cov", "mean")).reset_index()
ma["method"] = "Mondrian-APS"
allm = pd.concat([mm, ma], ignore_index=True)
tab = allm[allm.alpha == 0.1].groupby(["scenario", "method"])[["coverage", "size", "wcc"]].mean().round(3)
tab.to_csv("tab_mondrian_aps.csv"); out["mondrian_aps_table"] = tab.reset_index().to_dict("records")
e = allm[(allm.alpha == 0.1) & (allm.scenario == "exchangeable")]
pv = e.pivot_table(index=["task", "model"], columns="method", values="size")
out["mapS_size_vs_mlac_med_ratio"] = float((pv["Mondrian-APS"] / pv["Mondrian-LAC"]).median())
out["mapS_size_vs_lac_med_ratio"] = float((pv["Mondrian-APS"] / pv["LAC"]).median())
h = allm[(allm.alpha == 0.1) & (allm.scenario == "hard_subpop")]
out["hard_below85"] = h.groupby("method").apply(lambda d: float((d.coverage < 0.85).mean())).round(3).to_dict()

# ---------- calibration size ----------
cs = ext[ext.scenario == "cal_size"].groupby(["ncal", "method", "task", "model"]).agg(
    coverage=("coverage", "mean"), size=("size", "mean"), wcc=("worst_class_cov", "mean")).reset_index()
cst = cs.groupby(["ncal", "method"])[["coverage", "size", "wcc"]].mean().round(3)
cst.to_csv("tab_calsize.csv"); out["calsize"] = cst.reset_index().to_dict("records")
# share of task-learner blocks where Mondrian-LAC has an empty class-threshold problem: coverage spread
cs_sd = ext[ext.scenario == "cal_size"].groupby(["ncal", "method"]).coverage.std().round(4)
out["calsize_cov_sd"] = {f"{k[0]}_{k[1]}": v for k, v in cs_sd.items()}


# ---------- figures: label shift remedies and calibration size ----------
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
s = ls[ls.alpha == 0.1]
order = ["LAC", "APS", "RAPS", "Mondrian-LAC", "Mondrian-APS", "LS-weighted LAC (BBSE)", "LS-weighted LAC (oracle)"]
lab = ["LAC", "APS", "RAPS", "M-LAC", "M-APS", "W-LAC\n(BBSE)", "W-LAC\n(oracle)"]
bp = axes[0].boxplot([s[s.method == m].coverage.values for m in order], patch_artist=True, widths=0.6, flierprops=dict(markersize=2))
for p_ in bp["boxes"]: p_.set_facecolor("#9ecae1")
axes[0].axhline(0.9, ls="--", color="k", lw=0.8); axes[0].set_xticks(range(1, 8)); axes[0].set_xticklabels(lab, fontsize=7)
axes[0].set_ylabel("Coverage under label shift"); axes[0].set_title("(a) Remedies for label shift, target 0.90", fontsize=8.5)
t22 = cs[cs.ncal == 1000].task.unique()
for m, c in [("LAC", "#1f77b4"), ("Mondrian-LAC", "#2ca02c"), ("APS", "#d62728")]:
    d = cs[(cs.method == m) & (cs.task.isin(t22))].groupby("ncal").wcc.mean()
    axes[1].plot(d.index, d.values, marker="o", color=c, label=m)
axes[1].set_xscale("log"); axes[1].set_xlabel("Calibration set size"); axes[1].set_ylabel("Worst-class coverage")
axes[1].axhline(0.9, ls="--", color="k", lw=0.8); axes[1].legend(fontsize=7, frameon=False, loc="lower right")
axes[1].set_title(f"(b) Calibration size ({len(t22)} tasks)", fontsize=8.5)
plt.tight_layout(); plt.savefig("Fig7_remedies.png", dpi=300); plt.savefig("Fig7_remedies.pdf"); plt.close()
json.dump(out, open("stats_extra.json", "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in out.items() if k != "selection"}, indent=1, default=str)[:5000])
