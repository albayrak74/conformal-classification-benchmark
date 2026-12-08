import glob, json, numpy as np, pandas as pd
D = 0.05; G = 0.025
def load(files, keys):
    r = pd.concat([pd.read_csv(x) for x in glob.glob(files)], ignore_index=True)
    f = r[r.kind == "forecast"].pivot_table(index=keys, columns="estimator", values="value")
    f["true"] = r[r.kind == "forecast"].groupby(keys).true.first()
    rc = r[r.kind == "recal"].pivot_table(index=keys, columns="estimator", values=["value", "size"])
    rc.columns = [f"{a}_{b}" for a, b in rc.columns]
    x = f.join(rc).reset_index()
    x["RULE"] = x[["ATC", "BBSE"]].min(1)
    x["warn"] = x.RULE < 1 - x.alpha - G
    x["fail"] = x.true < 1 - x.alpha - D
    x["value_GATED"] = np.where(x.warn, x.value_QTC, x.value_STALE); x["size_GATED"] = np.where(x.warn, x.size_QTC, x.size_STALE)
    return x
cc = load("forecast/*.csv", ["task", "seed", "model", "alpha", "scenario", "family"])
ac = load("acled/forecast/*.csv", ["seed", "model", "test", "alpha", "family"])
ac["scenario"] = ac.test.map(lambda t: "acled_in" if t == "in-distribution" else ("acled_temporal" if t in ("2024", "2025") else "acled_geographic"))
X = pd.concat([cc, ac], ignore_index=True)
rows = []
for (sc, a), s in X.groupby(["scenario", "alpha"]):
    d = dict(scenario=sc, alpha=a, n=len(s), fail=s.fail.mean(), warn=s.warn.mean())
    for e in ["NAIVE", "SELF", "ATC", "BBSE", "OSW", "RULE"]:
        d[f"mae_{e}"] = (s[e] - s.true).abs().mean(); d[f"bias_{e}"] = (s[e] - s.true).mean()
    d["sens"] = s.warn[s.fail].mean() if s.fail.any() else np.nan
    d["spec"] = (~s.warn[~s.fail]).mean() if (~s.fail).any() else np.nan
    for m in ["STALE", "QTC", "BBSE", "OSW", "GATED"]:
        d[f"cov_{m}"] = s[f"value_{m}"].mean(); d[f"size_{m}"] = s[f"size_{m}"].mean()
        d[f"below_{m}"] = (s[f"value_{m}"] < 1 - a - D).mean()
    rows.append(d)
T = pd.DataFrame(rows); T.to_csv("forecast_table.csv", index=False)
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 60)
print(T[T.alpha == 0.1].round(3).T.to_string())
