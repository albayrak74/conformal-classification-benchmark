"""Real-shift case study on ACLED (Explosions/Remote violence events, 2022-2025).
Task: predict the sub-event type (air/drone strike, shelling/artillery/missile attack,
remote explosive/landmine/IED, grenade) from structured event attributes (no text).
Scenarios per seed: in-distribution (random split of 2022-2023), temporal shift (fit on
2022-2023, test on 2024 and 2025) and geographic shift (leave one region group out).
Usage: python run_acled.py <seed> ; writes acled/results/seed<seed>.csv
"""
import sys, os, time, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score
from run_cp import models, full_proba, methods, evaluate_sets, prep, ece
from run_extra import mondrian_aps, bbse_weights, weighted_lac
warnings.filterwarnings("ignore")

CLASSES = ["Air/drone strike", "Shelling/artillery/missile attack", "Remote explosive/landmine/IED", "Grenade"]
NUM = ["month", "time_precision", "geo_precision", "latitude", "longitude", "log_fat", "n_sources",
       "has_actor2", "has_assoc1", "has_assoc2"]
CAT = ["inter1", "inter2", "civilian_targeting", "region", "country", "source_scale"]
NTR, NCAL, NTEST = 12000, 4000, 4000
ALPHAS = [0.10, 0.05]
GEO = {"Europe": ["Europe"], "Middle East": ["Middle East"], "Southeast Asia": ["Southeast Asia"],
       "Africa": ["Northern Africa", "Western Africa", "Eastern Africa", "Middle Africa", "Southern Africa"]}


def load():
    d = pd.read_csv("acled/erv.csv.gz")
    d = d[d.sub_event_type.isin(CLASSES)].copy()
    d["y"] = d.sub_event_type.map({c: i for i, c in enumerate(CLASSES)})
    d["month"] = pd.to_datetime(d.event_date).dt.month
    d["log_fat"] = np.log1p(d.fatalities)
    d["civilian_targeting"] = d.civilian_targeting.fillna("none")
    for c in CAT:
        d[c] = d[c].fillna("missing").astype(str)
    return d.reset_index(drop=True)


def samp(df, n, rng):
    return df.iloc[rng.choice(len(df), min(n, len(df)), replace=False)]


def domain_auc(Xa, Xb, seed):
    """separability of calibration and test inputs (0.5 = no covariate shift)"""
    pz = prep(CAT, NUM, True).fit(pd.concat([Xa, Xb]))
    Z = np.asarray(pz.transform(pd.concat([Xa, Xb])), float); lab = np.r_[np.zeros(len(Xa)), np.ones(len(Xb))]
    p = cross_val_predict(LogisticRegression(max_iter=2000, C=1.0), Z, lab, cv=3, method="predict_proba")[:, 1]
    return roc_auc_score(lab, p)


def run(seed):
    d = load(); K = len(CLASSES); rng = np.random.default_rng(seed); rows = []
    early = d[d.year <= 2023]
    designs = []
    # in-distribution + temporal: one fit on 2022-2023
    tr = samp(early, NTR + NCAL + NTEST, rng)
    designs.append(("temporal", tr.iloc[:NTR], tr.iloc[NTR:NTR + NCAL],
                    {"in-distribution": tr.iloc[NTR + NCAL:],
                     "2024": samp(d[d.year == 2024], NTEST, rng), "2025": samp(d[d.year == 2025], NTEST, rng)}))
    for g, regs in GEO.items():
        src, tgt = d[~d.region.isin(regs)], d[d.region.isin(regs)]
        s = samp(src, NTR + NCAL, rng)
        designs.append(("geographic", s.iloc[:NTR], s.iloc[NTR:], {g: samp(tgt, NTEST, rng)}))
    for family, Tr, Ca, tests in designs:
        Xtr, ytr, Xc, yc = Tr[NUM + CAT], Tr.y.values, Ca[NUM + CAT], Ca.y.values
        pc_ = np.bincount(yc, minlength=K) / len(yc)
        for mname, mdl in models(CAT, NUM, seed).items():
            t0 = time.time(); mdl.fit(Xtr, ytr); Pc = full_proba(mdl, Xc, K)
            for tname, Te in tests.items():
                Xt, yt = Te[NUM + CAT], Te.y.values; Pt = full_proba(mdl, Xt, K)
                pt_ = np.bincount(yt, minlength=K) / len(yt)
                meta = dict(seed=seed, family=family, test=tname, model=mname, n_test=len(yt),
                            acc=(Pt.argmax(1) == yt).mean(), acc_cal=(Pc.argmax(1) == yc).mean(), ece=ece(Pt, yt),
                            tv_prior=0.5 * np.abs(pt_ - pc_).sum(), drone_prior_cal=pc_[0], drone_prior_test=pt_[0],
                            fit_s=time.time() - t0)
                if mname == "LR":
                    meta["domain_auc"] = domain_auc(Xc, Xt, seed)
                Uc, Ut = rng.random(len(yc)), rng.random(len(yt))
                for alpha in ALPHAS:
                    sets = methods(Pc, yc, Pt, alpha, K, rng)
                    sets["Mondrian-APS"] = mondrian_aps(Pc, yc, Pt, alpha, K, Uc, Ut)
                    sets["LS-weighted LAC (BBSE)"] = weighted_lac(Pc, yc, Pt, alpha, bbse_weights(Pc, yc, Pt, K))
                    sets["LS-weighted LAC (oracle)"] = weighted_lac(Pc, yc, Pt, alpha, pt_ / np.maximum(pc_, 1e-12))
                    for meth, C in sets.items():
                        r = evaluate_sets(C, yt, K)
                        cov = C[np.arange(len(yt)), yt]
                        r["drone_cov"] = cov[yt == 0].mean() if (yt == 0).sum() >= 5 else np.nan
                        rows.append(dict(**meta, alpha=alpha, method=meth, **r))
            print(seed, family, mname, f"{time.time()-t0:.0f}s", flush=True)
    os.makedirs("acled/results", exist_ok=True)
    pd.DataFrame(rows).to_csv(f"acled/results/seed{seed}.csv", index=False)


if __name__ == "__main__":
    run(int(sys.argv[1]))
