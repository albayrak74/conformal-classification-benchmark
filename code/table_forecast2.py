"""Monitoring tables for the revision (OpenML scenarios and ACLED designs, new draws):
forecast errors, detection AUROC of forecasts and accuracy signals, recalibration and the
warn-then-recalibrate rule with margin sensitivity. Writes tables_ext/monitor_*.csv"""
import glob, os, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
D, G = 0.05, 0.025
os.makedirs("tables_ext", exist_ok=True)


def load(files, keys):
    r = pd.concat([pd.read_csv(x) for x in glob.glob(files)], ignore_index=True)
    f = r[r.kind == "forecast"].pivot_table(index=keys, columns="estimator", values="value")
    f["true"] = r[r.kind == "forecast"].groupby(keys).true.first()
    s = r[r.kind == "signal"].pivot_table(index=keys, columns="estimator", values="value")
    s.columns = [f"sig_{c}" for c in s.columns]
    rc = r[r.kind == "recal"].pivot_table(index=keys, columns="estimator", values=["value", "size"])
    rc.columns = [f"{a}_{b}" for a, b in rc.columns]
    x = f.join(s).join(rc).reset_index()
    x["fail"] = x.true < 1 - x.alpha - D
    return x


cc = load("forecast2/*.csv", ["task", "seed", "model", "alpha", "scenario", "family"])
ac = load("acled/forecast2/*.csv", ["seed", "model", "test", "alpha", "family"])
ac["scenario"] = ac.test.map(lambda t: "acled_in" if t == "in-distribution" else ("acled_temporal" if t in ("2024", "2025") else "acled_geographic"))
X = pd.concat([cc, ac], ignore_index=True)
FC = ["NAIVE", "SELF", "ATC", "BBSE", "LEAP", "COT", "OSW"]
SIG = [c for c in X.columns if c.startswith("sig_")]
rows, det, sens = [], [], []
for (sc, a), s in X.groupby(["scenario", "alpha"]):
    tgt = 1 - a
    s = s.copy(); s["RULE"] = s[["ATC", "BBSE"]].min(1); s["RULE2"] = s[["ATC", "LEAP"]].min(1)
    d = dict(scenario=sc, alpha=a, n=len(s), fail=s.fail.mean())
    for e in FC + ["RULE"]:
        d[f"mae_{e}"] = (s[e] - s.true).abs().mean(); d[f"bias_{e}"] = (s[e] - s.true).mean()
    warn = s.RULE < tgt - G
    d["warn"] = warn.mean(); d["sens"] = warn[s.fail].mean() if s.fail.any() else np.nan
    d["false_alarm"] = warn[~s.fail].mean() if (~s.fail).any() else np.nan
    gv = np.where(warn, s.value_QTC, s.value_STALE); gs = np.where(warn, s.size_QTC, s.size_STALE)
    s["value_GATED"], s["size_GATED"] = gv, gs
    for m in ["STALE", "QTC", "BBSE", "OSW", "ECP", "GATED"]:
        if f"value_{m}" not in s: continue
        v = s[f"value_{m}"].dropna()
        d[f"cov_{m}"] = v.mean(); d[f"size_{m}"] = s[f"size_{m}"].dropna().mean(); d[f"below_{m}"] = (v < tgt - D).mean()
    rows.append(d)
    if s.fail.nunique() == 2:
        for e in FC + ["RULE", "RULE2"]:
            det.append(dict(scenario=sc, alpha=a, method=e, auroc=roc_auc_score(s.fail, tgt - s[e])))
        for e in SIG:
            det.append(dict(scenario=sc, alpha=a, method=e, auroc=roc_auc_score(s.fail, s[e])))
    for m in [0.0, 0.01, 0.025, 0.04, 0.05]:
        w = s.RULE < tgt - m
        g = np.where(w, s.value_QTC, s.value_STALE); gz = np.where(w, s.size_QTC, s.size_STALE)
        sens.append(dict(scenario=sc, alpha=a, margin=m, sens=w[s.fail].mean() if s.fail.any() else np.nan,
                         false_alarm=w[~s.fail].mean() if (~s.fail).any() else np.nan, cov_rule=g.mean(),
                         below_rule=(g < tgt - D).mean(), size_rule=gz.mean()))
pd.DataFrame(rows).round(6).to_csv("tables_ext/monitor_main.csv", index=False)
pd.DataFrame(det).round(4).to_csv("tables_ext/monitor_auroc.csv", index=False)
pd.DataFrame(sens).round(4).to_csv("tables_ext/monitor_margin.csv", index=False)
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 80)
T = pd.DataFrame(rows); print(T[T.alpha == 0.1].round(3).T.to_string())
A = pd.DataFrame(det); print(A[A.alpha == 0.1].pivot_table(index="method", columns="scenario", values="auroc").round(3))
