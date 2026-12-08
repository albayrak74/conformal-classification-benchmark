import glob, json, numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})
df = pd.concat([pd.read_csv(f) for f in glob.glob("results/*.csv")], ignore_index=True)
METH = ["LAC", "Mondrian-LAC", "APS", "RAPS", "Top-k"]
MOD = ["LR", "RF", "HGB", "MLP"]
COL = {"LAC": "#1f77b4", "Mondrian-LAC": "#ff7f0e", "APS": "#2ca02c", "RAPS": "#d62728", "Top-k": "#7f7f7f"}
out = {}
out["n_datasets"] = int(df.dataset.nunique())
out["n_runs"] = int(len(df))

ex = df[df.scenario == "exchangeable"]
# ---------- dataset summary ----------
ds = ex.groupby(["task", "dataset"]).agg(n=("n", "first"), K=("K", "first")).reset_index()
acc = ex[(ex.method == "LAC") & (ex.alpha == 0.1)].groupby(["dataset", "model"]).acc.mean().unstack()
ds = ds.merge(acc, left_on="dataset", right_index=True)
ds.sort_values("n").to_csv("tab_datasets.csv", index=False)

# ---------- per (dataset, model, method, alpha) means over seeds ----------
g = ex.groupby(["dataset", "model", "method", "alpha"]).agg(
    coverage=("coverage", "mean"), size=("size", "mean"), singleton=("singleton", "mean"),
    empty=("empty", "mean"), wcc=("worst_class_cov", "mean"), sscv=("sscv", "mean"),
    K=("K", "first")).reset_index()
# relative size w.r.t. LAC on same dataset/model/alpha
lac = g[g.method == "LAC"].set_index(["dataset", "model", "alpha"])["size"]
g["rel_size"] = g.apply(lambda r: r["size"] / lac.loc[(r.dataset, r.model, r.alpha)], axis=1)
g.to_csv("agg_exchangeable.csv", index=False)

# summary table (alpha = 0.10 and 0.05): mean over datasets
summ = g.groupby(["alpha", "method"]).agg(
    coverage=("coverage", "mean"), cov_sd=("coverage", "std"),
    rel_size_med=("rel_size", "median"), singleton=("singleton", "mean"), empty=("empty", "mean"),
    wcc=("wcc", "mean"), sscv=("sscv", "mean")).reset_index()
summ.to_csv("tab_summary_methods.csv", index=False)

# per-run validity: share of individual runs whose test coverage < 1-alpha - 2 binomial SE
ex2 = ex.copy()
ex2["ntest"] = (ex2.n * 0.2).round()
ex2["low"] = ex2.coverage < (1 - ex2.alpha) - 2 * np.sqrt(ex2.alpha * (1 - ex2.alpha) / ex2.ntest)
val = ex2.groupby(["alpha", "method"]).low.mean().unstack()
val.to_csv("tab_undercoverage.csv")

# ---------- Friedman + Nemenyi on set size (alpha=0.1) over dataset x model blocks ----------
def friedman_block(metric, alpha, methods, higher_better=False):
    sub = g[(g.alpha == alpha) & (g.method.isin(methods))]
    piv = sub.pivot_table(index=["dataset", "model"], columns="method", values=metric)[methods].dropna()
    vals = piv.values * (-1 if higher_better else 1)
    stat, p = stats.friedmanchisquare(*[vals[:, j] for j in range(vals.shape[1])])
    ranks = np.apply_along_axis(stats.rankdata, 1, vals).mean(0)
    k, N = len(methods), len(piv)
    q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850}[k]
    cd = q05 * np.sqrt(k * (k + 1) / (6 * N))
    return dict(stat=float(stat), p=float(p), N=int(N), ranks=dict(zip(methods, ranks.round(3))), cd=float(cd))

out["friedman_size_a10"] = friedman_block("size", 0.1, METH)
out["friedman_size_a10_noTopk"] = friedman_block("size", 0.1, METH[:4])
out["friedman_wcc_a10"] = friedman_block("wcc", 0.1, METH[:4], higher_better=True)
out["friedman_sscv_a10"] = friedman_block("sscv", 0.1, METH[:4])

# pairwise Wilcoxon (Holm) for size, alpha=0.1
sub = g[(g.alpha == 0.1) & (g.method.isin(METH[:4]))].pivot_table(index=["dataset", "model"], columns="method", values="size").dropna()
pairs = []
for i, a in enumerate(METH[:4]):
    for b in METH[:4][i + 1:]:
        w = stats.wilcoxon(sub[a], sub[b])
        pairs.append((a, b, float(w.pvalue), float((sub[a] - sub[b]).median())))
pv = np.array([p[2] for p in pairs]); order = np.argsort(pv); m = len(pv)
holm = np.empty(m); run = 0
for r, idx in enumerate(order):
    run = max(run, min(1, (m - r) * pv[idx])); holm[idx] = run
out["wilcoxon_size_a10"] = [dict(a=a, b=b, p=p, p_holm=float(h), med_diff=d) for (a, b, p, d), h in zip(pairs, holm)]

# robustness: Friedman ranks of set size and worst-class coverage within each learner
rob = {}
for mo in MOD:
    sub_ = g[(g.alpha == 0.1) & (g.model == mo) & (g.method.isin(METH[:4]))]
    for met, hb in [("size", False), ("wcc", True)]:
        pv_ = sub_.pivot_table(index="dataset", columns="method", values=met)[METH[:4]].dropna()
        v_ = pv_.values * (-1 if hb else 1)
        rob[f"{mo}_{met}"] = dict(zip(METH[:4], np.apply_along_axis(stats.rankdata, 1, v_).mean(0).round(2)))
out["per_learner_ranks"] = rob
# ---------- base model effects ----------
bm = g[(g.alpha == 0.1) & (g.method == "LAC")]
out["friedman_model_size_LAC"] = None
piv = bm.pivot_table(index="dataset", columns="model", values="size")[MOD].dropna()
st, p = stats.friedmanchisquare(*[piv[c] for c in MOD])
out["friedman_model_size_LAC"] = dict(stat=float(st), p=float(p), ranks=dict(zip(MOD, np.apply_along_axis(stats.rankdata, 1, piv.values).mean(0).round(3))), N=int(len(piv)))
accm = ex[(ex.method == "LAC") & (ex.alpha == 0.1)].groupby(["dataset", "model"]).agg(acc=("acc", "mean"), ece=("ece", "mean"), size=("size", "mean"), K=("K", "first")).reset_index()
accm["norm_size"] = (accm["size"] - 1) / (accm["K"] - 1)
rho = stats.spearmanr(accm.acc, accm.norm_size)
out["spearman_acc_normsize"] = dict(rho=float(rho.statistic), p=float(rho.pvalue))
# does calibration error predict class-conditional failure?
wm = g[(g.alpha == 0.1) & (g.method == "LAC")].merge(accm[["dataset", "model", "ece"]], on=["dataset", "model"])
r2 = stats.spearmanr(wm.ece, wm.wcc, nan_policy="omit")
out["spearman_ece_wcc_LAC"] = dict(rho=float(r2.statistic), p=float(r2.pvalue))

# ---------- shift scenarios ----------
sh = df.groupby(["scenario", "alpha", "method"]).agg(coverage=("coverage", "mean"), size=("size", "mean"),
                                                     wcc=("worst_class_cov", "mean")).reset_index()
sh.to_csv("tab_shift.csv", index=False)
# per dataset/model coverage under shifts, alpha=.1
def cov_tab(scn):
    s = df[(df.scenario == scn) & (df.alpha == 0.1)].groupby(["dataset", "model", "method"]).coverage.mean().reset_index()
    return s
ls_ = cov_tab("label_shift"); hs = cov_tab("hard_subpop"); ft = cov_tab("feature_tail")
out["label_shift_share_below_0.85"] = ls_.groupby("method").apply(lambda d: float((d.coverage < 0.85).mean())).to_dict()
out["hard_share_below_0.85"] = hs.groupby("method").apply(lambda d: float((d.coverage < 0.85).mean())).to_dict()
out["ft_share_below_0.85"] = ft.groupby("method").apply(lambda d: float((d.coverage < 0.85).mean())).to_dict()
out["ft_mean_cov"] = ft.groupby("method").coverage.mean().round(4).to_dict()
pf = ft.pivot_table(index=["dataset", "model"], columns="method", values="coverage").dropna()
for m_ in ["APS","RAPS","Mondrian-LAC"]:
    w_ = stats.wilcoxon(pf[m_], pf["LAC"]); out[f"ft_{m_}_vs_lac"] = dict(p=float(w_.pvalue), med_diff=float((pf[m_]-pf["LAC"]).median()))
out["hard_mean_cov"] = hs.groupby("method").coverage.mean().round(4).to_dict()
out["label_mean_cov"] = ls_.groupby("method").coverage.mean().round(4).to_dict()
# label shift: Mondrian vs LAC paired
pl = ls_.pivot_table(index=["dataset", "model"], columns="method", values="coverage").dropna()
w = stats.wilcoxon(pl["Mondrian-LAC"], pl["LAC"])
out["label_shift_mondrian_vs_lac"] = dict(p=float(w.pvalue), med_diff=float((pl["Mondrian-LAC"] - pl["LAC"]).median()))
ph = hs.pivot_table(index=["dataset", "model"], columns="method", values="coverage").dropna()
w = stats.wilcoxon(ph["APS"], ph["LAC"])
out["hard_aps_vs_lac"] = dict(p=float(w.pvalue), med_diff=float((ph["APS"] - ph["LAC"]).median()))
w = stats.wilcoxon(ph["RAPS"], ph["LAC"])
out["hard_raps_vs_lac"] = dict(p=float(w.pvalue), med_diff=float((ph["RAPS"] - ph["LAC"]).median()))

json.dump(out, open("stats.json", "w"), indent=1, default=float)

# ================= FIGURES =================
# Fig 2: coverage distribution per method (alpha=0.1, exchangeable)
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
for ax, alpha in zip(axes, [0.10, 0.05]):
    data = [g[(g.alpha == alpha) & (g.method == m)].coverage.values for m in METH]
    bp = ax.boxplot(data, patch_artist=True, widths=0.6, showfliers=True, flierprops=dict(markersize=2))
    for patch, m in zip(bp["boxes"], METH): patch.set_facecolor(COL[m]); patch.set_alpha(0.6)
    ax.axhline(1 - alpha, color="k", ls="--", lw=0.8)
    ax.set_xticks(range(1, 6)); ax.set_xticklabels(METH, rotation=30, ha="right")
    ax.set_ylabel("Empirical coverage"); ax.set_title(f"(1 - α) = {1-alpha:.2f}")
plt.tight_layout(); plt.savefig("Fig2_coverage.png", dpi=300); plt.savefig("Fig2_coverage.pdf"); plt.close()

# Fig 3: relative set size vs LAC per base model (alpha=0.1)
fig, ax = plt.subplots(figsize=(7.2, 2.8))
w = 0.18
for j, m in enumerate(["Mondrian-LAC", "APS", "RAPS", "Top-k"]):
    vals = [g[(g.alpha == 0.1) & (g.method == m) & (g.model == mo)].rel_size.median() for mo in MOD]
    ax.bar(np.arange(4) + (j - 1.5) * w, vals, w, color=COL[m], label=m)
ax.axhline(1, color="k", lw=0.8, ls="--")
ax.set_xticks(range(4)); ax.set_xticklabels(MOD); ax.set_ylabel("Median set size relative to LAC")
ax.legend(ncol=4, frameon=False, fontsize=8, loc="upper left")
plt.tight_layout(); plt.savefig("Fig3_relsize.png", dpi=300); plt.savefig("Fig3_relsize.pdf"); plt.close()

# Fig 4: CD diagram (simple) for set size and worst-class coverage
def cd_plot(ax, res, title):
    ranks = res["ranks"]; cd = res["cd"]; k = len(ranks)
    lo, hi = 1, k
    ax.set_xlim(lo - 0.2, hi + 0.2); ax.set_ylim(0.35, 1.6); ax.axis("off")
    ax.hlines(1.2, lo, hi, color="k", lw=0.8)
    for t in range(lo, hi + 1):
        ax.vlines(t, 1.15, 1.25, color="k", lw=0.8); ax.text(t, 1.32, str(t), ha="center", fontsize=8)
    items = sorted(ranks.items(), key=lambda x: x[1])
    for i, (m, r) in enumerate(items):
        y = 0.95 - 0.17 * i
        ax.plot([r, r], [1.2, y], color=COL[m], lw=0.8)
        side = lo - 0.15 if r < (lo + hi) / 2 else hi + 0.15
        ax.plot([r, side], [y, y], color=COL[m], lw=0.8)
        ax.text(side, y + 0.02, f"{m} ({r:.2f})", ha="right" if side < r else "left", va="bottom", fontsize=7.5)
    ax.hlines(1.45, lo, lo + cd, color="k", lw=1.5); ax.text(lo + cd / 2, 1.5, f"CD = {cd:.2f}", ha="center", fontsize=7.5)
    ax.set_title(title, fontsize=9, pad=2)

fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.1))
cd_plot(axes[0], out["friedman_size_a10_noTopk"], "Average set size (lower rank = smaller)")
cd_plot(axes[1], out["friedman_wcc_a10"], "Worst-class coverage (lower rank = higher)")
plt.tight_layout(); plt.savefig("Fig4_cd.png", dpi=300); plt.savefig("Fig4_cd.pdf"); plt.close()

# Fig 5: shift scenarios coverage
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9))
for ax, (scn, nm) in zip(axes, [("label_shift", "(a) Label shift"), ("feature_tail", "(b) Feature-space tail"), ("hard_subpop", "(c) Low-confidence half")]):
    s = cov_tab(scn)
    data = [s[s.method == m].coverage.values for m in METH]
    bp = ax.boxplot(data, patch_artist=True, widths=0.6, flierprops=dict(markersize=2))
    for patch, m in zip(bp["boxes"], METH): patch.set_facecolor(COL[m]); patch.set_alpha(0.6)
    ax.axhline(0.9, color="k", ls="--", lw=0.8)
    ax.set_xticks(range(1, 6)); ax.set_xticklabels(METH, rotation=30, ha="right")
    ax.set_ylabel("Empirical coverage" if scn == "label_shift" else ""); ax.set_title(nm, fontsize=8.5)
plt.tight_layout(); plt.savefig("Fig5_shift.png", dpi=300); plt.savefig("Fig5_shift.pdf"); plt.close()

# Fig 6: accuracy vs normalised set size (LAC, alpha=.1)
fig, ax = plt.subplots(figsize=(3.6, 3.0))
mk = {"LR": "o", "RF": "s", "HGB": "^", "MLP": "D"}
for mo in MOD:
    s = accm[accm.model == mo]; ax.scatter(s.acc, s.norm_size, s=12, marker=mk[mo], alpha=0.7, label=mo)
ax.set_xlabel("Top-1 accuracy"); ax.set_ylabel("Normalised set size (|C|-1)/(K-1)")
ax.legend(frameon=False, fontsize=7.5)
plt.tight_layout(); plt.savefig("Fig6_acc_size.png", dpi=300); plt.savefig("Fig6_acc_size.pdf"); plt.close()
print(json.dumps(out, indent=1, default=float)[:3000])
