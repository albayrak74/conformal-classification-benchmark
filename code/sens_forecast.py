import glob, numpy as np, pandas as pd, json
from analyze_forecast import prep
def load():
    r = pd.concat([pd.read_csv(x) for x in glob.glob("forecast/*.csv")], ignore_index=True)
    f,t,rc = prep(r, ["task","seed","model","alpha","scenario","family"])
    d=f.copy(); d["true"]=t; rc2=rc.copy(); rc2.columns=[f"{a}_{b}" for a,b in rc2.columns]; d=d.join(rc2).reset_index()
    d["setting"]=d.scenario
    r = pd.concat([pd.read_csv(x) for x in glob.glob("acled/forecast/*.csv")], ignore_index=True)
    f,t,rc = prep(r, ["seed","model","test","alpha","family"])
    e=f.copy(); e["true"]=t; rc2=rc.copy(); rc2.columns=[f"{a}_{b}" for a,b in rc2.columns]; e=e.join(rc2).reset_index()
    e["setting"]=e.test.map(lambda x:"acled_temporal" if x in("2024","2025") else ("acled_in" if x=="in-distribution" else "acled_geographic"))
    return pd.concat([d,e],ignore_index=True)
D=load(); rows=[]
for a in [0.1,0.05]:
  for m in [0.0,0.01,0.025,0.04,0.05]:
    for s in ["exchangeable","label_shift","feature_tail","acled_temporal","acled_geographic"]:
        x=D[(D.alpha==a)&(D.setting==s)]; tgt=1-a
        fail=x.true<tgt-0.05; warn=x.MIN2<tgt-m
        g=np.where(warn,x.value_QTC,x.value_STALE); gs=np.where(warn,x.size_QTC,x.size_STALE)
        rows.append(dict(alpha=a,margin=m,setting=s,n=len(x),fail=fail.mean(),warn=warn.mean(),
            sens=warn[fail].mean() if fail.any() else np.nan, false_alarm=warn[~fail].mean() if (~fail).any() else np.nan,
            cov_stale=x.value_STALE.mean(),cov_rule=g.mean(),below_rule=(g<tgt-0.05).mean(),size_stale=x.size_STALE.mean(),size_rule=gs.mean()))
T=pd.DataFrame(rows).round(4); T.to_csv("forecast_sensitivity.csv",index=False)
pd.set_option("display.width",250); print(T[T.alpha==0.1].to_string(index=False))
