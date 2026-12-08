"""Figures for the revision: Fig. 7 (recent constructions), Fig. 8 (label-shift remedies and
calibration size), Fig. 10 (online conformal methods on the ACLED stream)."""
import glob, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#555555", "axes.labelcolor": "#222222", "xtick.color": "#444444",
                     "ytick.color": "#444444", "grid.color": "#e3e3e3"})
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
INK = "#222222"
NAME = {"ConfTS-APS": "ST-APS", "Mondrian-LAC": "M-LAC", "Mondrian-APS": "M-APS"}
FAM = {"LAC": BLUE, "ECP-LAC": BLUE, "APS": ORANGE, "RAPS": ORANGE, "SAPS": ORANGE, "ERAPS": ORANGE, "TS-APS": ORANGE,
       "ConfTS-APS": ORANGE, "Mondrian-LAC": AQUA, "Mondrian-APS": AQUA, "RC3P": AQUA, "CCP": AQUA}

d = pd.concat([pd.read_csv(f) for f in glob.glob("results_ext/*.csv")])
blk = d.groupby(["task", "model", "alpha", "scenario", "method"]).agg(
    coverage=("coverage", "mean"), size=("size", "mean"), worst=("worst_class_cov", "mean")).reset_index()
b = blk[blk.alpha == 0.1]

# ---------- Fig. 7 ----------
SETS = ["LAC", "Mondrian-LAC", "APS", "RAPS", "Mondrian-APS", "SAPS", "RC3P", "CCP", "ERAPS", "TS-APS", "ConfTS-APS"]
ex = b[b.scenario == "exchangeable"].pivot_table(index=["task", "model"], columns="method", values="size")
rel = {m: float((ex[m] / ex["LAC"]).median()) for m in SETS}
wc = b[b.scenario == "exchangeable"].groupby("method").worst.mean()
hc = b[b.scenario == "hard_subpop"].groupby("method").coverage.mean()
lc = b[b.scenario == "label_shift"].groupby("method").coverage.mean()
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.1))
LA = {"LAC": ("LAC", (6, -2)), "Mondrian-LAC": ("M-LAC", (-34, 2)), "RC3P": ("RC3P", (6, -6)), "APS": ("APS, TS-APS", (6, 4)),
      "RAPS": ("RAPS", (6, -9)), "SAPS": ("SAPS", (-30, 2)), "ERAPS": ("ERAPS", (6, -3)), "ConfTS-APS": ("ST-APS", (-34, -2)),
      "CCP": ("CCP", (6, -4)), "Mondrian-APS": ("M-APS", (-34, 2))}
for m in SETS:
    ax[0].scatter(rel[m], wc[m], s=36, color=FAM[m], edgecolor="white", linewidth=1.2, zorder=3)
    if m in LA:
        ax[0].annotate(LA[m][0], (rel[m], wc[m]), xytext=LA[m][1], textcoords="offset points", fontsize=7, color=INK)
ax[0].set_xlabel("Median set size relative to LAC (exchangeable)"); ax[0].set_ylabel("Mean worst-class coverage")
ax[0].set_title("(a) Efficiency against class-wise coverage", fontsize=8.5); ax[0].grid(True, lw=0.5)
LB = {"LAC": ("LAC", (6, -2)), "Mondrian-LAC": ("M-LAC, RC3P", (-58, 4)), "APS": ("APS, RAPS, TS-APS", (7, 2)),
      "Mondrian-APS": ("M-APS", (-34, -3)), "SAPS": ("SAPS", (6, -6)), "ERAPS": ("ERAPS, ST-APS", (10, -10)), "CCP": ("CCP", (6, -3))}
for m in SETS:
    ax[1].scatter(lc[m], hc[m], s=36, color=FAM[m], edgecolor="white", linewidth=1.2, zorder=3)
    if m in LB:
        ax[1].annotate(LB[m][0], (lc[m], hc[m]), xytext=LB[m][1], textcoords="offset points", fontsize=7, color=INK)
ax[1].axhline(0.9, ls="--", color="#777777", lw=0.8); ax[1].axvline(0.9, ls="--", color="#777777", lw=0.8)
ax[1].set_xlabel("Mean coverage under label shift"); ax[1].set_ylabel("Mean coverage, low-confidence half")
ax[1].set_title("(b) Robustness to the two failure modes", fontsize=8.5); ax[1].grid(True, lw=0.5)
from matplotlib.lines import Line2D
h = [Line2D([], [], marker="o", ls="", color=c, label=l) for c, l in [(BLUE, "threshold score"), (ORANGE, "adaptive / rank score"), (AQUA, "class or cluster conditional")]]
fig.legend(handles=h, fontsize=7, frameon=False, loc="lower center", ncol=3)
plt.tight_layout(rect=(0, 0.06, 1, 1)); plt.savefig("Fig7_recent.png", dpi=300); plt.close()

# ---------- Fig. 8 ----------
ord_ = ["LAC", "Mondrian-LAC", "Mondrian-APS", "RC3P", "ECP-LAC", "W-LAC(BBSE)", "W-LAC(EM)", "W-LAC(PAC)", "RV-LAC", "W-LAC(oracle)"]
lab = ["LAC", "M-LAC", "M-APS", "RC3P", "ECP", "W-LAC\nBBSE", "W-LAC\nEM", "W-LAC\nPAC", "RV-LAC", "W-LAC\noracle"]
s = b[b.scenario == "label_shift"]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1.6, 1]))
bp = axes[0].boxplot([s[s.method == m].coverage.values for m in ord_], patch_artist=True, widths=0.6,
                     flierprops=dict(markersize=2, markeredgecolor="#777777"), medianprops=dict(color=INK))
for p_ in bp["boxes"]: p_.set_facecolor("#9dc8f7"); p_.set_edgecolor("#1b64be")
axes[0].axhline(0.9, ls="--", color="k", lw=0.8); axes[0].set_xticks(range(1, len(ord_) + 1)); axes[0].set_xticklabels(lab, fontsize=6.5)
axes[0].set_ylabel("Coverage under label shift"); axes[0].set_title("(a) Remedies for label shift, target 0.90", fontsize=8.5)
ext = pd.concat([pd.read_csv(f) for f in glob.glob("results_extra/*.csv")])
cs = ext[ext.scenario == "cal_size"].groupby(["ncal", "method", "task", "model"]).agg(wcc=("worst_class_cov", "mean")).reset_index()
t22 = cs[cs.ncal == 1000].task.unique()
for m, c in [("LAC", BLUE), ("Mondrian-LAC", AQUA), ("APS", ORANGE)]:
    dd = cs[(cs.method == m) & (cs.task.isin(t22))].groupby("ncal").wcc.mean()
    axes[1].plot(dd.index, dd.values, marker="o", ms=4, lw=2, color=c, label=NAME.get(m, m))
axes[1].set_xscale("log"); axes[1].set_xlabel("Calibration set size"); axes[1].set_ylabel("Worst-class coverage")
axes[1].axhline(0.9, ls="--", color="k", lw=0.8); axes[1].legend(fontsize=7, frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.55))
axes[1].set_title(f"(b) Calibration size ({len(t22)} tasks)", fontsize=8.5)
plt.tight_layout(); plt.savefig("Fig8_remedies.png", dpi=300); plt.close()

# ---------- Fig. 10 ----------
fs = glob.glob("acled/monthly/*.csv")
if fs:
    mo = pd.concat([pd.read_csv(f) for f in fs])
    g = mo.groupby(["method", "month"])[["coverage", "size"]].mean().reset_index()
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for m, c in [("STATIC", "#7a7a7a"), ("ACI", BLUE), ("PID", ORANGE), ("Decay-QT", MAGENTA), ("SAOCP", AQUA)]:
        x = g[g.method == m]
        ax[0].plot(range(len(x)), x.coverage, lw=2, color=c, label=m.replace("STATIC", "static"))
        ax[1].plot(range(len(x)), x["size"], lw=2, color=c, label=m.replace("STATIC", "static"))
    months = g[g.method == "ACI"].month.tolist(); ticks = [i for i, mm in enumerate(months) if mm.endswith(("-01", "-07"))]
    for a_ in ax:
        a_.set_xticks(ticks); a_.set_xticklabels([months[i] for i in ticks], fontsize=7); a_.grid(True, lw=0.5)
    ax[0].axhline(0.9, ls="--", color="k", lw=0.8); ax[0].set_ylabel("Monthly coverage (LAC score)")
    ax[1].set_ylabel("Mean set size (labels)"); ax[0].legend(fontsize=7, frameon=False, loc="lower left", ncol=2)
    ax[0].set_title("(a) Coverage of 2024–2025 events, target 0.90", fontsize=8.5)
    ax[1].set_title("(b) Price in set size", fontsize=8.5)
    plt.tight_layout(); plt.savefig("Fig10_online.png", dpi=300); plt.close()
print("ok")
