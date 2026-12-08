import glob, json, numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False})
r = pd.concat([pd.read_csv(f) for f in glob.glob("acled/results/*.csv")], ignore_index=True)
TESTS = ["in-distribution", "2024", "2025", "Europe", "Middle East", "Southeast Asia", "Africa"]
METH = ["LAC", "Mondrian-LAC", "APS", "RAPS", "Mondrian-APS", "LS-weighted LAC (BBSE)", "LS-weighted LAC (oracle)", "Top-k"]
SHORT = {"LAC": "LAC", "Mondrian-LAC": "M-LAC", "APS": "APS", "RAPS": "RAPS", "Mondrian-APS": "M-APS",
         "LS-weighted LAC (BBSE)": "W-LAC (BBSE)", "LS-weighted LAC (oracle)": "W-LAC (oracle)", "Top-k": "Top-k"}
out = {"n_runs": int(len(r)), "seeds": int(r.seed.nunique())}
d = pd.read_csv("acled/erv.csv.gz")
out["n_events_all"] = int(len(d)); out["class_counts"] = d.sub_event_type.value_counts().to_dict()
# block = seed x model; means over blocks
b = r.groupby(["alpha", "test", "method", "seed", "model"]).agg(cov=("coverage", "mean"), size=("size", "mean"),
                                                                wcc=("worst_class_cov", "mean"), drone=("drone_cov", "mean")).reset_index()
summ = b.groupby(["alpha", "test", "method"]).agg(cov=("cov", "mean"), size=("size", "mean"), wcc=("wcc", "mean"),
                                                   drone=("drone", "mean"), below=("cov", lambda x: float((x < 0.85).mean()))).reset_index()
summ.round(4).to_csv("acled/tab_acled_summary.csv", index=False)
desc = r[(r.alpha == 0.1) & (r.method == "LAC")].groupby("test").agg(acc=("acc", "mean"), acc_cal=("acc_cal", "mean"),
        tv=("tv_prior", "mean"), drone_cal=("drone_prior_cal", "mean"), drone_test=("drone_prior_test", "mean"),
        auc=("domain_auc", "mean")).reindex(TESTS)
desc.round(4).to_csv("acled/tab_acled_shift.csv"); out["shift"] = desc.round(4).to_dict("index")
out["acc_by_model"] = r[(r.alpha == 0.1) & (r.method == "LAC")].groupby(["test", "model"]).acc.mean().round(3).unstack().to_dict("index")
# paired comparisons at alpha=0.1 over shifted tests pooled (seed x model x test blocks)
s = b[(b.alpha == 0.1) & (b.test != "in-distribution")]
pv = s.pivot_table(index=["test", "seed", "model"], columns="method", values="cov")
cmp_ = {}
for m in METH:
    if m == "LAC": continue
    w = stats.wilcoxon(pv[m], pv["LAC"])
    cmp_[m] = dict(med_gain=float((pv[m] - pv["LAC"]).median()), p=float(w.pvalue), share_better=float((pv[m] > pv["LAC"]).mean()))
out["vs_LAC_shifted"] = cmp_
for grp, tests in [("temporal", ["2024", "2025"]), ("geographic", ["Europe", "Middle East", "Southeast Asia", "Africa"])]:
    g = summ[(summ.alpha == 0.1) & summ.test.isin(tests)].groupby("method")[["cov", "size", "drone", "below"]].mean()
    out[f"mean_{grp}"] = g.round(4).to_dict("index")
# coverage gap vs accuracy drop (LAC)
lac = b[(b.alpha == 0.1) & (b.method == "LAC")].merge(
    r[(r.alpha == 0.1) & (r.method == "LAC")][["test", "seed", "model", "acc", "acc_cal", "tv_prior"]], on=["test", "seed", "model"])
lac["gap"] = 0.9 - lac["cov"]; lac["accdrop"] = lac.acc_cal - lac.acc
out["spearman_gap_accdrop"] = dict(zip(["rho", "p"], map(float, stats.spearmanr(lac.gap, lac.accdrop))))
json.dump(out, open("acled/stats_acled.json", "w"), indent=1, default=float)

# ---------- Table 6 (alpha = 0.10) ----------
t = summ[summ.alpha == 0.1].pivot_table(index="method", columns="test", values="cov").reindex(METH)[TESTS]
z = summ[summ.alpha == 0.1].pivot_table(index="method", columns="test", values="size").reindex(METH)[TESTS]
hdr = "| Procedure | " + " | ".join(["In-dist."] + TESTS[1:]) + " |"
lines = [hdr, "|---" * (len(TESTS) + 1) + "|"]
for m in METH:
    lines.append(f"| {SHORT[m]} | " + " | ".join(f"{t.loc[m, c]:.3f} ({z.loc[m, c]:.2f})" for c in TESTS) + " |")
open("acled/A_t6.txt", "w").write("\n".join(lines) + "\n")
lines2 = ["| Test set | Events (drone share) | Accuracy | Calibration accuracy | Prior shift (TV) | Domain AUC |", "|---|---|---|---|---|---|"]
for c in TESTS:
    q = desc.loc[c]
    lines2.append(f"| {c} | {q.drone_test:.2f} | {q.acc:.3f} | {q.acc_cal:.3f} | {q.tv:.2f} | {q.auc:.2f} |")
open("acled/A_t6b.txt", "w").write("\n".join(lines2) + "\n")

# ---------- Fig. 8 ----------
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
show = ["LAC", "Mondrian-LAC", "APS", "Mondrian-APS", "LS-weighted LAC (BBSE)", "Top-k"]
cols = ["#1f77b4", "#ff7f0e", "#2ca02c", "#8c564b", "#9467bd", "#7f7f7f"]
mk = ["o", "s", "^", "D", "v", "x"]
for ax, key, ttl in [(axes[0], "cov", "(a) Marginal coverage"), (axes[1], "drone", "(b) Coverage of air/drone strikes")]:
    for j, (m, c) in enumerate(zip(show, cols)):
        v = summ[(summ.alpha == 0.1) & (summ.method == m)].set_index("test")[key].reindex(TESTS)
        ax.plot(np.arange(len(TESTS)) + (j - 2.5) * 0.06, v.values, marker=mk[j], ls="none", color=c, label=SHORT[m], ms=5)
    ax.axhline(0.9, ls="--", color="k", lw=0.8); ax.axvline(0.5, color="0.6", lw=0.6); ax.axvline(2.5, color="0.6", lw=0.6)
    ax.set_xticks(range(len(TESTS))); ax.set_xticklabels(["In-dist.", "2024", "2025", "Europe", "Middle\nEast", "SE Asia", "Africa"], fontsize=7.5)
    ax.set_title(ttl, fontsize=8.5)
axes[0].set_ylabel("Coverage (target 0.90)"); axes[0].set_ylim(0.2, 1.0)
axes[0].legend(fontsize=6.5, frameon=False, loc="lower left", ncol=2)
plt.tight_layout(); plt.savefig("Fig8_acled.png", dpi=300); plt.savefig("Fig8_acled.pdf"); plt.close()
print(json.dumps({k: v for k, v in out.items() if k not in ("class_counts",)}, indent=1, default=float)[:6000])
print(open("acled/A_t6.txt").read()); print(open("acled/A_t6b.txt").read())
