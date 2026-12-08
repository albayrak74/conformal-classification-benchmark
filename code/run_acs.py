"""Second real-shift case study: ACS Income (folktables definition; Ding et al. 2021). Models are fitted
and calibrated on California 2018 and tested on California 2018 (in-distribution), California 2021,
2022 and 2023 (temporal shift) and on Texas, New York, Florida and Puerto Rico 2018 (geographic shift).
All set constructions and label-shift remedies of the extended comparison, the PAC label-shift sets of
Si et al. (2024) and the label-free coverage forecasts are evaluated.
Usage: python run_acs.py <seed> ; writes acs/ext/seed<seed>.csv and acs/forecast2/seed<seed>.csv"""
import sys, os, time, warnings
import numpy as np, pandas as pd
from run_cp import models, full_proba, evaluate_sets
from run_extra import weighted_lac
from run_cp import prep
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score
from extended import extended_methods
from forecast2 import evaluate2
from pac_ci import pac_ci_lac
warnings.filterwarnings("ignore")
CAT = ["COW", "MAR", "OCCP", "POBP", "RELP", "SEX", "RAC1P"]; NUM = ["AGEP", "SCHL", "WKHP"]
NTR, NCAL, NTEST = 12000, 4000, 4000; ALPHAS = [0.10, 0.05]; K = 2
TESTS = [("in-distribution", None), ("CA 2021", (2021, "CA")), ("CA 2022", (2022, "CA")), ("CA 2023", (2023, "CA")),
         ("Texas", (2018, "TX")), ("New York", (2018, "NY")), ("Florida", (2018, "FL")), ("Puerto Rico", (2018, "PR"))]


def domain_auc(Xa, Xb):
    """separability of calibration and test inputs (0.5 = no covariate shift)"""
    X = pd.concat([Xa, Xb]); Z = np.asarray(prep(CAT, NUM, True).fit_transform(X), float)
    lab = np.r_[np.zeros(len(Xa)), np.ones(len(Xb))]
    p = cross_val_predict(LogisticRegression(max_iter=2000), Z, lab, cv=3, method="predict_proba")[:, 1]
    return roc_auc_score(lab, p)


def run(seed):
    d = pd.read_csv("acs/acs_income.csv.gz")
    for c in CAT: d[c] = d[c].astype(int).astype(str)
    rng = np.random.default_rng(seed)
    src = d[(d.year == 2018) & (d.state == "CA")]
    s = src.iloc[rng.choice(len(src), NTR + NCAL + NTEST, replace=False)]
    Tr, Ca = s.iloc[:NTR], s.iloc[NTR:NTR + NCAL]
    tests = {}
    for name, key in TESTS:
        if key is None: tests[name] = s.iloc[NTR + NCAL:]
        else:
            t = d[(d.year == key[0]) & (d.state == key[1])]; tests[name] = t.iloc[rng.choice(len(t), NTEST, replace=False)]
    rows, frows = [], []; yc = Ca.y.values; pc_ = np.bincount(yc, minlength=K) / len(yc)
    for mi, (mname, mdl) in enumerate(models(CAT, NUM, seed).items()):
        t0 = time.time(); mdl.fit(Tr[NUM + CAT], Tr.y.values); Pc = full_proba(mdl, Ca[NUM + CAT], K)
        acc_cal = (Pc.argmax(1) == yc).mean()
        for ti, (tname, Te) in enumerate(tests.items()):
            Pt = full_proba(mdl, Te[NUM + CAT], K); yt = Te.y.values; pt_ = np.bincount(yt, minlength=K) / len(yt)
            meta = dict(seed=seed, test=tname, model=mname, acc=(Pt.argmax(1) == yt).mean(), acc_cal=acc_cal,
                        pos_prior_cal=pc_[1], pos_prior_test=pt_[1], tv_prior=0.5 * np.abs(pt_ - pc_).sum())
            if mi == 0:
                meta["domain_auc"] = domain_auc(Ca[NUM + CAT], Te[NUM + CAT])
            for alpha in ALPHAS:
                r2 = np.random.default_rng([seed, mi, ti, int(alpha * 100)])
                sets = extended_methods(Pc, yc, Pt, alpha, K, r2, shift_remedies=True)
                sets["W-LAC(oracle)"] = weighted_lac(Pc, yc, Pt, alpha, pt_ / np.maximum(pc_, 1e-12))
                sets["W-LAC(PAC-CI)"], _ = pac_ci_lac(Pc, yc, Pt, alpha, K, np.random.default_rng([seed, mi, ti, int(alpha * 100), 11]), solver="ige")
                for meth, C in sets.items():
                    r = evaluate_sets(C, yt, K); cov = C[np.arange(len(yt)), yt]
                    rows.append(dict(**meta, alpha=alpha, method=meth, pos_cov=cov[yt == 1].mean(), neg_cov=cov[yt == 0].mean(), **r))
                for r in evaluate2(Pc, yc, Pt, yt, alpha, K, np.random.default_rng([seed, mi, ti, int(alpha * 100), 9])):
                    frows.append(dict(seed=seed, model=mname, test=tname, alpha=alpha, acc=meta["acc"], **r))
        print(seed, mname, f"{time.time()-t0:.0f}s", flush=True)
    for sub, rr in [("ext", rows), ("forecast2", frows)]:
        os.makedirs(f"acs/{sub}", exist_ok=True); pd.DataFrame(rr).to_csv(f"acs/{sub}/seed{seed}.csv", index=False)


if __name__ == "__main__":
    sd = int(sys.argv[1]); lock = f"acs/.lock{sd}"
    if os.path.exists(f"acs/ext/seed{sd}.csv") or os.path.exists(lock): sys.exit(0)
    open(lock, "w").close(); run(sd)
