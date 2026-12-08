"""Tables of the second revision (main text: ms/tabs, Online Resource 3: ms/supp_tabs) and the numbers
quoted in the text (tables_ext/numbers_v3.json), computed from the result files."""
import glob, json, os, numpy as np, pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare
MS = os.environ.get("MS_OUT", "/home/claude/A2/ms"); N = {}
os.makedirs(f"{MS}/tabs", exist_ok=True); os.makedirs(f"{MS}/supp_tabs", exist_ok=True)
NAME = {"ConfTS-APS": "ST-APS", "W-LAC(BBSE)": "W-LAC (BBSE)", "W-LAC(EM)": "W-LAC (EM)", "W-LAC(PAC)": "W-LAC (PAC-B)",
        "W-LAC(PAC-CI)": "W-LAC (PAC-Si)", "W-LAC(oracle)": "W-LAC (oracle priors)"}
f3 = lambda v: "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"
f2 = lambda v: "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.2f}"
pc = lambda v: "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{100 * v:.0f}%"


def md(header, rows):
    out = ["| " + " | ".join(header) + " |", "|:--|" + "|".join([":-:"] * (len(header) - 1)) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out) + "\n"


TIDS = open("tids.txt").read().split()
E = pd.concat([pd.read_csv(f"results_ext/{t}.csv") for t in TIDS])
P = pd.read_csv("results_pac/pac_ci.csv.gz"); P = P[P.method == "W-LAC(PAC-CI)"]
cols = ["task", "model", "alpha", "scenario", "method"]
B = pd.concat([E, P]).groupby(cols, as_index=False)[["coverage", "size", "singleton", "worst_class_cov"]].mean()
FULL = P.groupby(cols, as_index=False).full_set.mean()


def blk(a, sc, m):
    return B[(B.alpha == a) & (B.scenario == sc) & (B.method == m)].set_index(["task", "model"])


# ---------- Table 3: label-shift remedies ----------
rows = []
for m in ["LAC", "APS", "Mondrian-LAC", "Mondrian-APS", "RC3P", "ECP-LAC", "W-LAC(BBSE)", "W-LAC(EM)", "W-LAC(PAC)",
          "W-LAC(PAC-CI)", "RV-LAC", "W-LAC(oracle)"]:
    r = [NAME.get(m, m)]
    for a in [0.1, 0.05]:
        b = blk(a, "label_shift", m); r += [f3(b.coverage.mean()), f2(b["size"].mean()), pc((b.coverage < 1 - a - 0.05).mean())]
    e = blk(0.1, "exchangeable", m); l = blk(0.1, "exchangeable", "LAC")
    r.append("–" if m == "W-LAC(oracle)" else f3(float((e["size"] / l["size"]).median())))
    rows.append(r)
open(f"{MS}/tabs/t5.md", "w").write(md(["Procedure", "Coverage (0.90)", "Size (0.90)", "Share below 0.85", "Coverage (0.95)",
                                         "Size (0.95)", "Share below 0.90", "Rel. size, exch. (0.90)"], rows))
fs = FULL[(FULL.alpha == 0.1) & (FULL.scenario == "label_shift")]
N["pac_full_ls_0.1"] = float(fs.full_set.mean())
N["pac_full_ls_0.05"] = float(FULL[(FULL.alpha == 0.05) & (FULL.scenario == "label_shift")].full_set.mean())
Pk = P[(P.alpha == 0.1) & (P.scenario == "label_shift")]
N["pac_full_by_K"] = Pk.groupby(pd.cut(Pk.K, [0, 2, 10, 30])).full_set.mean().round(3).astype(str).to_dict()
N["pac_full_by_K"] = {str(k): v for k, v in N["pac_full_by_K"].items()}
N["pac_full_K26"] = float(Pk[Pk.K >= 11].full_set.mean())

# ---------- real shift: ACLED and ACS ----------
A = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("acled/ext/seed*.csv"))])
AP = [pd.read_csv(f) for f in sorted(glob.glob("acled/pac/seed*.csv"))]
if AP:
    AP = pd.concat(AP); chk = AP[AP.method == "LAC-check"].merge(A[A.method == "LAC"], on=["seed", "family", "test", "model", "alpha"])
    N["acled_pac_check_maxdiff"] = float((chk.coverage_x - chk.coverage_y).abs().max()); N["acled_pac_seeds"] = int(AP.seed.nunique())
    A = pd.concat([A, AP[AP.method == "W-LAC(PAC-CI)"]])
C = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("acs/ext/seed*.csv"))])
GEO = ["Europe", "Middle East", "Southeast Asia", "Africa"]; ST = ["Texas", "New York", "Florida"]
ROWS = ["LAC", "Mondrian-LAC", "APS", "RAPS", "Mondrian-APS", "SAPS", "RC3P", "CCP", "ERAPS", "ConfTS-APS", "ECP-LAC",
        "W-LAC(BBSE)", "W-LAC(EM)", "W-LAC(PAC)", "W-LAC(PAC-CI)", "RV-LAC", "W-LAC(oracle)"]


def realtab(a, with_size):
    ca = A[A.alpha == a].groupby(["method", "test"])[["coverage", "size"]].mean()
    cc = C[C.alpha == a].groupby(["method", "test"])[["coverage", "size"]].mean()
    rows = []
    for m in ROWS:
        def g(df, tests):
            try:
                v = df.loc[[(m, t) for t in tests]]; return v.coverage.mean(), v["size"].mean()
            except KeyError:
                return np.nan, np.nan
        cells = [g(ca, ["in-distribution"]), g(ca, ["2024"]), g(ca, ["2025"]), g(ca, GEO),
                 g(cc, ["in-distribution"]), g(cc, ["CA 2023"]), g(cc, ST), g(cc, ["Puerto Rico"])]
        rows.append([NAME.get(m, m)] + [(f3(c) + (f" ({f2(s)})" if with_size else "")) for c, s in cells])
    return rows


H = ["Procedure", "ACLED in-dist.", "ACLED 2024", "ACLED 2025", "ACLED held-out regions", "ACS in-dist.", "ACS CA 2023",
     "ACS TX, NY, FL", "ACS Puerto Rico"]
open(f"{MS}/tabs/t7.md", "w").write(md(H, realtab(0.1, False)))
open(f"{MS}/supp_tabs/s_real_size_0.1.md", "w").write(md(H, realtab(0.1, True)))
open(f"{MS}/supp_tabs/s_real_size_0.05.md", "w").write(md(H, realtab(0.05, True)))

# full per-test tables (supplement)
TA = ["in-distribution", "2024", "2025"] + GEO
TC = ["in-distribution", "CA 2021", "CA 2022", "CA 2023", "Texas", "New York", "Florida", "Puerto Rico"]
for name, D, T in [("acled", A, TA), ("acs", C, TC)]:
    g = D[D.alpha == 0.1].groupby(["method", "test"])[["coverage", "size"]].mean()
    rows = [[NAME.get(m, m)] + [f"{f3(g.loc[(m, t)].coverage)} ({f2(g.loc[(m, t)]['size'])})" if (m, t) in g.index else "–" for t in T] for m in ROWS]
    open(f"{MS}/supp_tabs/s_{name}_full.md", "w").write(md(["Procedure"] + T, rows))

# shift description (supplement) and numbers
ra = pd.read_csv("../repo/conformal-classification-benchmark/results/acled_results.csv.gz") if os.path.exists("../repo/conformal-classification-benchmark/results/acled_results.csv.gz") else None
u = C[(C.alpha == 0.1) & (C.method == "LAC")]
desc = u.groupby("test")[["acc", "acc_cal", "pos_prior_test", "tv_prior"]].mean().loc[TC]
desc["domain_auc"] = u.dropna(subset=["domain_auc"]).groupby("test").domain_auc.mean().loc[TC]
rows = [[t, f2(r.pos_prior_test), f3(r.acc), f3(r.acc_cal), f2(r.tv_prior), f2(r.domain_auc)] for t, r in desc.iterrows()]
open(f"{MS}/supp_tabs/s_acs_shift.md", "w").write(md(["Test set", "Share above USD 50 000", "Accuracy", "Calibration accuracy",
                                                    "Prior shift (TV)", "Domain AUC"], rows))
N["acs_desc"] = desc.round(4).to_dict("index")
cov = C[C.alpha == 0.1].groupby(["method", "test"]).coverage.mean()
N["acs_cov"] = {m: {t: round(float(cov.loc[(m, t)]), 4) for t in TC} for m in ROWS}
N["acs_cov_states"] = {m: round(float(cov.loc[[(m, t) for t in ST]].mean()), 4) for m in ROWS}
lac = C[(C.alpha == 0.1) & (C.method == "LAC")]
N["acs_lac_below85"] = lac.groupby("test").coverage.apply(lambda v: float((v < 0.85).mean())).to_dict()
sh = C[(C.alpha == 0.1) & (C.test != "in-distribution")].pivot_table(index=["seed", "test", "model"], columns="method", values="coverage")
N["acs_gain"] = {m: dict(med=float(np.median(sh[m] - sh.LAC)), better=float((sh[m] > sh.LAC).mean())) for m in sh.columns if m != "LAC"}
sz = C[C.alpha == 0.1].groupby(["method", "test"])["size"].mean()
N["acs_size"] = {m: {t: round(float(sz.loc[(m, t)]), 3) for t in TC} for m in ROWS}
cova = A[A.alpha == 0.1].groupby(["method", "test"]).coverage.mean()
N["acled_cov"] = {m: {t: round(float(cova.loc[(m, t)]), 4) for t in TA if (m, t) in cova.index} for m in ROWS}
N["acled_cov_geo"] = {m: round(float(cova.loc[[(m, t) for t in GEO]].mean()), 4) for m in ROWS if (m, "Europe") in cova.index}
if AP is not None and len(AP):
    ap = AP[(AP.alpha == 0.1) & (AP.method == "W-LAC(PAC-CI)")]
    N["acled_pac_full"] = ap.groupby("test").full_set.mean().round(3).to_dict()
    N["acled_pac_size"] = ap.groupby("test")["size"].mean().round(3).to_dict()

# ---------- monitoring table with ACS rows ----------
mm = pd.read_csv("tables_ext/monitor_main.csv")
r = pd.concat([pd.read_csv(f) for f in glob.glob("acs/forecast2/*.csv")])
keys = ["seed", "model", "test", "alpha", "family"]
f = r[r.kind == "forecast"].pivot_table(index=keys, columns="estimator", values="value"); f["true"] = r[r.kind == "forecast"].groupby(keys).true.first()
rc = r[r.kind == "recal"].pivot_table(index=keys, columns="estimator", values=["value", "size"]); rc.columns = [f"{a}_{b}" for a, b in rc.columns]
x = f.join(rc).reset_index(); x = x[x.alpha == 0.1]
x["grp"] = x.test.map(lambda t: "in" if t == "in-distribution" else ("acs_temporal" if t.startswith("CA") else "acs_geographic"))
FCN = {"NAIVE": "nominal", "SELF": "self", "ATC": "ATC", "BBSE": "BBSE", "LEAP": "LEAP", "COT": "COT", "OSW": "OSW"}
acs_rows = {}
for gname, s in x.groupby("grp"):
    if gname == "in": continue
    fail = s.true < 0.85; warn = s[["ATC", "BBSE"]].min(axis=1) < 0.875
    mae = {e: float((s[e] - s.true).abs().mean()) for e in FCN if e != "NAIVE"}
    best = sorted(mae, key=mae.get)
    gv = np.where(warn, s.value_QTC, s.value_STALE); gs = np.where(warn, s.size_QTC, s.size_STALE)
    acs_rows[gname] = dict(fail=float(fail.mean()), b1=best[0], m1=mae[best[0]], b2=best[1], m2=mae[best[1]],
                           naive=float((s.NAIVE - s.true).abs().mean()),
                           sens=float(warn[fail].mean()) if fail.any() else np.nan, fa=float(warn[~fail].mean()) if (~fail).any() else np.nan,
                           cs=float(s.value_STALE.mean()), cr=float(gv.mean()), ss=float(s.size_STALE.mean()), sr=float(gs.mean()),
                           ecp=float(s[s.family == "LAC"].value_ECP.mean()), mae_all={k: round(v, 4) for k, v in mae.items()})
N["acs_monitor"] = acs_rows
LABEL = [("exchangeable", "OpenML, exchangeable"), ("label_shift", "OpenML, label shift"), ("feature_tail", "OpenML, feature tail"),
         ("acled_temporal", "ACLED, 2024–2025"), ("acled_geographic", "ACLED, held-out regions")]
FC = ["SELF", "ATC", "BBSE", "LEAP", "COT", "OSW"]
mm1 = mm[mm.alpha == 0.1].set_index("scenario")
rows = []
for sc, lab in LABEL:
    q = mm1.loc[sc]; mae = {e: q[f"mae_{e}"] for e in FC}; best = sorted(mae, key=mae.get)
    sens = "–" if q.fail < 0.01 or np.isnan(q.sens) else pc(q.sens)
    fa = "–" if np.isnan(q.false_alarm) else pc(q.false_alarm)
    rows.append([lab, f"{100 * q.fail:.1f}%", f"{FCN[best[0]]} {mae[best[0]]:.3f} ({q.mae_NAIVE:.3f})", f"{FCN[best[1]]} {mae[best[1]]:.3f}",
                 sens, fa, f"{q.cov_STALE:.3f} → {q.cov_GATED:.3f}", f"{q.size_STALE:.2f} → {q.size_GATED:.2f}", f"{q.cov_ECP:.3f}"])
for gname, lab in [("acs_temporal", "ACS, CA 2021–2023"), ("acs_geographic", "ACS, other states")]:
    q = acs_rows[gname]
    rows.append([lab, f"{100 * q['fail']:.1f}%", f"{FCN[q['b1']]} {q['m1']:.3f} ({q['naive']:.3f})", f"{FCN[q['b2']]} {q['m2']:.3f}",
                 pc(q['sens']), pc(q['fa']), f"{q['cs']:.3f} → {q['cr']:.3f}", f"{q['ss']:.2f} → {q['sr']:.2f}", f"{q['ecp']:.3f}"])
open(f"{MS}/tabs/t9.md", "w").write(md(["Setting", "Failing batches", "Best forecast, MAE (nominal)", "Second best, MAE", "Warnings among failures",
                                         "False alarms", "Coverage: stale → rule", "Set size: stale → rule", "ECP coverage (LAC)"], rows))
json.dump(N, open("tables_ext/numbers_v3.json", "w"), indent=1, default=float)
print(json.dumps({k: N[k] for k in ["pac_full_ls_0.1", "pac_full_by_K", "acs_monitor"]}, indent=1, default=float)[:3000])
