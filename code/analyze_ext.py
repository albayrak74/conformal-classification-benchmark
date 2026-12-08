"""Tables and statistics for the extended comparison (revision).
Writes tables_ext/*.csv and stats_ext.json"""
import glob, json, os
import numpy as np, pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon, rankdata
from sklearn.metrics import roc_auc_score
os.makedirs("tables_ext", exist_ok=True)
S = {}

d = pd.concat([pd.read_csv(f) for f in glob.glob("results_ext/*.csv")])
blk = d.groupby(["task", "model", "alpha", "scenario", "method"]).agg(
    coverage=("coverage", "mean"), size=("size", "mean"), singleton=("singleton", "mean"),
    worst=("worst_class_cov", "mean"), sscv=("sscv", "mean")).reset_index()
S["n_tasks"] = int(d.task.nunique()); S["n_blocks"] = int(blk[["task", "model"]].drop_duplicates().shape[0])
S["n_configs"] = int(len(d))

ORDER = ["LAC", "Mondrian-LAC", "APS", "RAPS", "Mondrian-APS", "SAPS", "RC3P", "CCP", "ERAPS", "TS-APS",
         "ConfTS-APS", "ECP-LAC", "W-LAC(BBSE)", "W-LAC(EM)", "W-LAC(PAC)", "RV-LAC", "W-LAC(oracle)"]
for a in [0.1, 0.05]:
    tg = 1 - a
    rows = []
    for meth in ORDER:
        r = {"method": meth}
        for sc in ["exchangeable", "label_shift", "feature_tail", "hard_subpop"]:
            b = blk[(blk.alpha == a) & (blk.scenario == sc) & (blk.method == meth)]
            if not len(b): continue
            lac = blk[(blk.alpha == a) & (blk.scenario == sc) & (blk.method == "LAC")].set_index(["task", "model"])["size"]
            rel = (b.set_index(["task", "model"])["size"] / lac).median()
            r[f"{sc}_cov"] = b.coverage.mean(); r[f"{sc}_size"] = b["size"].mean(); r[f"{sc}_relsize"] = rel
            r[f"{sc}_below"] = (b.coverage < tg - 0.05).mean(); r[f"{sc}_worst"] = b.worst.mean()
            if sc == "exchangeable":
                r["singleton"] = b.singleton.mean(); r["sscv"] = b.sscv.mean()
        rows.append(r)
    pd.DataFrame(rows).round(4).to_csv(f"tables_ext/summary_alpha{a}.csv", index=False)


def friedman(metric, scen, a, meths, higher_better):
    b = blk[(blk.alpha == a) & (blk.scenario == scen) & (blk.method.isin(meths))]
    p = b.pivot_table(index=["task", "model"], columns="method", values=metric).dropna()[meths]
    X = p.values * (-1 if higher_better else 1)
    R = np.apply_along_axis(rankdata, 1, X)
    st = friedmanchisquare(*[X[:, j] for j in range(X.shape[1])])
    k, n = X.shape[1], X.shape[0]
    q = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219,
         12: 3.268, 13: 3.313, 14: 3.354, 15: 3.391, 16: 3.426, 17: 3.458}[k]
    cd = q * np.sqrt(k * (k + 1) / (6 * n))
    return dict(ranks=dict(zip(meths, R.mean(0).round(3).tolist())), chi2=float(st.statistic), p=float(st.pvalue),
                n=int(n), cd=float(cd))


SETS = ["LAC", "Mondrian-LAC", "APS", "RAPS", "Mondrian-APS", "SAPS", "RC3P", "CCP", "ERAPS", "TS-APS", "ConfTS-APS"]
S["friedman_size_exch_0.1"] = friedman("size", "exchangeable", 0.1, SETS, False)
S["friedman_worst_exch_0.1"] = friedman("worst", "exchangeable", 0.1, SETS, True)
S["friedman_cov_hard_0.1"] = friedman("coverage", "hard_subpop", 0.1, SETS, True)
LS = ["LAC", "Mondrian-LAC", "Mondrian-APS", "RC3P", "W-LAC(BBSE)", "W-LAC(EM)", "W-LAC(PAC)", "RV-LAC"]
S["friedman_cov_ls_0.1"] = friedman("coverage", "label_shift", 0.1, LS, True)


def pair(m1, m2, metric, scen, a=0.1):
    b = blk[(blk.alpha == a) & (blk.scenario == scen)]
    p = b.pivot_table(index=["task", "model"], columns="method", values=metric)[[m1, m2]].dropna()
    diff = p[m1] - p[m2]
    return dict(median_diff=float(diff.median()), p=float(wilcoxon(diff).pvalue) if (diff != 0).any() else 1.0,
                share_m1_better=float((diff > 0).mean()))


S["pairs"] = {
    "RC3P_vs_MLAC_size_exch": pair("RC3P", "Mondrian-LAC", "size", "exchangeable"),
    "RC3P_vs_MLAC_worst_exch": pair("RC3P", "Mondrian-LAC", "worst", "exchangeable"),
    "SAPS_vs_APS_size_exch": pair("SAPS", "APS", "size", "exchangeable"),
    "SAPS_vs_APS_cov_hard": pair("SAPS", "APS", "coverage", "hard_subpop"),
    "SAPS_vs_LAC_size_exch": pair("SAPS", "LAC", "size", "exchangeable"),
    "CCP_vs_MLAC_worst_exch": pair("CCP", "Mondrian-LAC", "worst", "exchangeable"),
    "CCP_vs_MLAC_size_exch": pair("CCP", "Mondrian-LAC", "size", "exchangeable"),
    "ERAPS_vs_APS_size_exch": pair("ERAPS", "APS", "size", "exchangeable"),
    "ConfTS_vs_APS_size_exch": pair("ConfTS-APS", "APS", "size", "exchangeable"),
    "TS_vs_APS_size_exch": pair("TS-APS", "APS", "size", "exchangeable"),
    "MAPS_vs_RC3P_cov_hard": pair("Mondrian-APS", "RC3P", "coverage", "hard_subpop"),
    "WEM_vs_WBBSE_cov_ls": pair("W-LAC(EM)", "W-LAC(BBSE)", "coverage", "label_shift"),
    "WPAC_vs_WBBSE_cov_ls": pair("W-LAC(PAC)", "W-LAC(BBSE)", "coverage", "label_shift"),
    "RV_vs_MLAC_size_ls": pair("RV-LAC", "Mondrian-LAC", "size", "label_shift"),
    "ECP_vs_LAC_cov_ls": pair("ECP-LAC", "LAC", "coverage", "label_shift"),
}
# binary vs multiclass for ECP (entropy <= log 2 < 1 means no scaling for binary tasks)
e = blk[(blk.alpha == 0.1) & (blk.method.isin(["ECP-LAC", "LAC"]))].merge(
    d[["task", "K"]].drop_duplicates(), on="task")
S["ecp_identical_share_binary"] = float((e[e.K == 2].pivot_table(index=["task", "model", "scenario"], columns="method",
                                        values="coverage").diff(axis=1).iloc[:, -1].abs() < 1e-12).mean())

# ---------- monitoring ----------
f = pd.concat([pd.read_csv(x) for x in glob.glob("forecast2/*.csv")])
f["fail"] = f.true < (1 - f.alpha) - 0.05
fc = f[f.kind == "forecast"].copy(); fc["err"] = (fc.value - fc.true).abs()
mae = fc[fc.alpha == 0.1].groupby(["scenario", "estimator"]).err.mean().unstack()
mae.round(4).to_csv("tables_ext/forecast_mae_0.1.csv")
key = ["task", "seed", "model", "alpha", "scenario", "family"]
# detection AUROC: forecasts (shortfall from target) and accuracy-type signals
det = []
for sc in ["label_shift", "feature_tail"]:
    for kind in ["forecast", "signal"]:
        g = f[(f.kind == kind) & (f.scenario == sc) & (f.alpha == 0.1)]
        for est, h in g.groupby("estimator"):
            sc_ = (1 - h.alpha - h.value) if kind == "forecast" else h.value
            if h.fail.nunique() == 2:
                det.append(dict(scenario=sc, estimator=est, kind=kind, auroc=roc_auc_score(h.fail, sc_),
                                fail_rate=h.fail.mean()))
    # warn rule min(ATC, BBSE)
    g = fc[(fc.scenario == sc) & (fc.alpha == 0.1) & fc.estimator.isin(["ATC", "BBSE"])]
    mn = g.groupby(key).agg(value=("value", "min"), fail=("fail", "first"), alpha=("alpha", "first"))
    det.append(dict(scenario=sc, estimator="min(ATC,BBSE)", kind="forecast",
                    auroc=roc_auc_score(mn.fail, 1 - mn.alpha - mn.value), fail_rate=mn.fail.mean(),
                    recall_warn=float(((mn.value < 0.875) & mn.fail).sum() / mn.fail.sum())))
    g = fc[(fc.scenario == sc) & (fc.alpha == 0.1) & fc.estimator.isin(["ATC", "LEAP"])]
    mn = g.groupby(key).agg(value=("value", "min"), fail=("fail", "first"), alpha=("alpha", "first"))
    det.append(dict(scenario=sc, estimator="min(ATC,LEAP)", kind="forecast",
                    auroc=roc_auc_score(mn.fail, 1 - mn.alpha - mn.value), fail_rate=mn.fail.mean(),
                    recall_warn=float(((mn.value < 0.875) & mn.fail).sum() / mn.fail.sum())))
pd.DataFrame(det).round(4).to_csv("tables_ext/detection_auroc_0.1.csv", index=False)
rc = f[(f.kind == "recal") & (f.alpha == 0.1)].groupby(["scenario", "family", "estimator"])[["value", "size"]].mean()
rc.round(4).to_csv("tables_ext/recal_0.1.csv")

json.dump(S, open("stats_ext.json", "w"), indent=1)
print(json.dumps(S, indent=1)[:4000])
