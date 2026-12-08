import glob, json, sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from scipy import stats


def prep(r, keys):
    f = r[r.kind == "forecast"].pivot_table(index=keys, columns="estimator", values="value")
    true = r[r.kind == "forecast"].groupby(keys).true.first()
    f["MIN"] = f[["ATC", "BBSE", "SELF", "OSW"]].min(1)
    f["MED"] = f[["ATC", "BBSE", "SELF", "OSW"]].median(1)
    f["MIN2"] = f[["ATC", "BBSE"]].min(1)
    rc = r[r.kind == "recal"].pivot_table(index=keys, columns="estimator", values=["value", "size"])
    return f, true, rc


def summarise(f, true, rc, alpha_col="alpha", group=None, delta=0.05):
    E = ["NAIVE", "SELF", "ATC", "BBSE", "OSW", "MIN", "MIN2", "MED"]
    out = {}
    df = f.copy(); df["true"] = true; df = df.reset_index()
    df["fail"] = df.true < (1 - df[alpha_col]) - delta
    for e in E:
        err = df[e] - df.true
        d = dict(mae=float(err.abs().mean()), bias=float(err.mean()))
        if df.fail.nunique() == 2 and e != "NAIVE":
            d["auc_fail"] = float(roc_auc_score(df.fail, -df[e]))
            warn = df[e] < (1 - df[alpha_col]) - delta
            d["sens"] = float(warn[df.fail].mean()); d["spec"] = float((~warn[~df.fail]).mean())
        out[e] = d
    # recalibration incl. gated QTC (apply QTC only when the MIN2 forecast warns)
    R = rc.copy(); R.columns = [f"{a}_{b}" for a, b in R.columns]; R = R.reset_index()
    R = R.merge(df[[c for c in df.columns if c not in E + ["fail"]] + ["MIN2"]], on=[c for c in R.columns if c in df.columns and c not in ("true",)], how="left")
    warn = R.MIN2 < (1 - R[alpha_col]) - delta / 2
    R["value_GATED"] = np.where(warn, R.value_QTC, R.value_STALE); R["size_GATED"] = np.where(warn, R.size_QTC, R.size_STALE)
    rec = {}
    for m in ["STALE", "QTC", "BBSE", "OSW", "GATED"]:
        v = R[f"value_{m}"]; t = 1 - R[alpha_col]
        rec[m] = dict(cov=float(v.mean()), below=float((v < t - delta).mean()), over=float((v > t + 0.03).mean()),
                      size=float(R[f"size_{m}"].mean()))
    out["recal"] = rec
    return out


if __name__ == "__main__":
    res = {}
    # ---- OpenML ----
    r = pd.concat([pd.read_csv(x) for x in glob.glob("forecast/*.csv")], ignore_index=True)
    keys = ["task", "seed", "model", "alpha", "scenario", "family"]
    f, true, rc = prep(r, keys)
    for sc in ["exchangeable", "label_shift", "feature_tail", "hard_subpop"]:
        for a in [0.1, 0.05]:
            m = (f.index.get_level_values("scenario") == sc) & (f.index.get_level_values("alpha") == a)
            res[f"cc18_{sc}_{a}"] = summarise(f[m], true[m], rc[m])
    # ---- ACLED ----
    r = pd.concat([pd.read_csv(x) for x in glob.glob("acled/forecast/*.csv")], ignore_index=True)
    keys = ["seed", "model", "test", "alpha", "family"]
    f, true, rc = prep(r, keys)
    groups = {"in-dist": ["in-distribution"], "temporal": ["2024", "2025"], "geographic": ["Europe", "Middle East", "Southeast Asia", "Africa"]}
    for g, tests in groups.items():
        for a in [0.1, 0.05]:
            m = f.index.get_level_values("test").isin(tests) & (f.index.get_level_values("alpha") == a)
            res[f"acled_{g}_{a}"] = summarise(f[m], true[m], rc[m])
    json.dump(res, open("forecast_stats.json", "w"), indent=1)
    rows = []
    for k, v in res.items():
        for e, d in v.items():
            if e == "recal":
                for m, dd in d.items(): rows.append(dict(setting=k, part="recal", method=m, **dd))
            else:
                rows.append(dict(setting=k, part="forecast", method=e, **d))
    T = pd.DataFrame(rows); T.to_csv("forecast_summary.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print(T[T.part == "forecast"].pivot_table(index="setting", columns="method", values="mae").round(3))
    print(T[T.part == "forecast"].pivot_table(index="setting", columns="method", values="auc_fail").round(3))
    print(T[T.part == "forecast"].pivot_table(index="setting", columns="method", values="sens").round(2))
    print(T[T.part == "forecast"].pivot_table(index="setting", columns="method", values="spec").round(2))
    print(T[T.part == "recal"].pivot_table(index="setting", columns="method", values=["cov", "below", "size"]).round(3))
