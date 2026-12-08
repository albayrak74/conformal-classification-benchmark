import glob, json, numpy as np, pandas as pd
from scipy import stats
r = pd.concat([pd.read_csv(f) for f in glob.glob("tune/*.csv")], ignore_index=True)
M4 = ["LAC", "Mondrian-LAC", "APS", "RAPS"]
out = {"tasks": int(r.task.nunique()), "seeds": int(r.seed.nunique())}
b = r.groupby(["alpha", "task", "model", "version", "method"]).agg(cov=("coverage", "mean"), size=("size", "mean"),
        wcc=("worst_class_cov", "mean"), sscv=("sscv", "mean"), acc=("acc", "mean"), ece=("ece", "mean")).reset_index()
a = b[(b.alpha == 0.1) & (b.method == "LAC")].pivot_table(index=["task", "model"], columns="version", values=["acc", "ece", "size"])
out["acc_default"] = float(a["acc"]["default"].mean()); out["acc_tuned"] = float(a["acc"]["tuned"].mean())
out["acc_gain_median"] = float((a["acc"]["tuned"] - a["acc"]["default"]).median())
out["acc_gain_by_model"] = (a["acc"]["tuned"] - a["acc"]["default"]).groupby(level="model").mean().round(4).to_dict()
out["share_acc_improved"] = float((a["acc"]["tuned"] > a["acc"]["default"]).mean())
out["ece_default"] = float(a["ece"]["default"].mean()); out["ece_tuned"] = float(a["ece"]["tuned"].mean())
res = {}
for alpha in [0.1, 0.05]:
    s = b[b.alpha == alpha]
    summ = s.groupby(["version", "method"]).agg(cov=("cov", "mean"), size=("size", "mean"), wcc=("wcc", "mean"),
                                                 sscv=("sscv", "mean")).round(4)
    res[str(alpha)] = summ.reset_index().to_dict("records")
    sz = s.pivot_table(index=["task", "model", "method"], columns="version", values="size")
    out[f"size_ratio_median_{alpha}"] = (sz.tuned / sz.default).groupby(level="method").median().round(4).to_dict()
    for met, hb in [("size", False), ("wcc", True), ("sscv", False)]:
        for v in ["default", "tuned"]:
            p = s[(s.version == v) & s.method.isin(M4)].pivot_table(index=["task", "model"], columns="method", values=met)[M4].dropna()
            vals = p.values * (-1 if hb else 1)
            rk = np.apply_along_axis(stats.rankdata, 1, vals)
            st, pv = stats.friedmanchisquare(*vals.T)
            out[f"fr_{met}_{v}_{alpha}"] = dict(ranks=dict(zip(M4, rk.mean(0).round(2))), stat=float(st), p=float(pv), N=len(p))
        # block-level agreement of method rankings
        pd_ = s[(s.version == "default") & s.method.isin(M4)].pivot_table(index=["task", "model"], columns="method", values=met)[M4]
        pt_ = s[(s.version == "tuned") & s.method.isin(M4)].pivot_table(index=["task", "model"], columns="method", values=met)[M4]
        tau = [stats.kendalltau(pd_.loc[i], pt_.loc[i])[0] for i in pd_.index if pd_.loc[i].nunique() > 1 and pt_.loc[i].nunique() > 1]
        out[f"kendall_{met}_{alpha}"] = dict(mean=float(np.nanmean(tau)), share_identical=float(np.mean(np.isclose(tau, 1))))
        best_d = pd_.idxmin(1) if not hb else pd_.idxmax(1); best_t = pt_.idxmin(1) if not hb else pt_.idxmax(1)
        out[f"same_best_{met}_{alpha}"] = float((best_d == best_t).mean())
    # LAC still smallest / Mondrian still best worst-class coverage
    for v in ["default", "tuned"]:
        q = s[s.version == v].pivot_table(index=["task", "model"], columns="method", values="size")[M4]
        out[f"lac_smallest_{v}_{alpha}"] = float((q.idxmin(1) == "LAC").mean())
        w = s[s.version == v].pivot_table(index=["task", "model"], columns="method", values="wcc")[M4]
        out[f"mlac_best_wcc_{v}_{alpha}"] = float((w.idxmax(1) == "Mondrian-LAC").mean())
        out[f"mean_cov_{v}_{alpha}"] = s[s.version == v].groupby("method")["cov"].mean().round(4).to_dict()
out["summary"] = res
json.dump(out, open("tune/stats_tune.json", "w"), indent=1, default=float)
tab = pd.DataFrame(res["0.1"]); tab.to_csv("tune/tab_tune.csv", index=False)
print(json.dumps({k: v for k, v in out.items() if k != "summary"}, indent=1, default=float))
print(tab.pivot_table(index="method", columns="version", values=["cov", "size", "wcc", "sscv"]).round(3))
