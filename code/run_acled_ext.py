"""Extended ACLED real-shift case study (revision): recent set constructions, label-shift remedies and
label-free monitoring baselines on the same designs and draws as run_acled.py, plus an online stream
of 2024-2025 events for online conformal methods.
Usage: python run_acled_ext.py <seed> ; writes acled/ext/seed<seed>.csv, acled/forecast2/seed<seed>.csv,
acled/online/seed<seed>.csv
"""
import sys, os, time, warnings
import numpy as np, pandas as pd
from run_cp import models, full_proba, evaluate_sets, aps_all, qhat
from run_extra import weighted_lac
from run_acled import load, samp, NUM, CAT, CLASSES, NTR, NCAL, NTEST, ALPHAS, GEO
from extended import extended_methods
from forecast2 import evaluate2
import online_cp as oc
warnings.filterwarnings("ignore")
NSTREAM = 12000


def run(seed):
    d = load(); K = len(CLASSES); rng = np.random.default_rng(seed)
    early = d[d.year <= 2023]; designs = []
    tr = samp(early, NTR + NCAL + NTEST, rng)
    designs.append(("temporal", tr.iloc[:NTR], tr.iloc[NTR:NTR + NCAL],
                    {"in-distribution": tr.iloc[NTR + NCAL:],
                     "2024": samp(d[d.year == 2024], NTEST, rng), "2025": samp(d[d.year == 2025], NTEST, rng)}))
    for g, regs in GEO.items():
        src, tgt = d[~d.region.isin(regs)], d[d.region.isin(regs)]
        s = samp(src, NTR + NCAL, rng)
        designs.append(("geographic", s.iloc[:NTR], s.iloc[NTR:], {g: samp(tgt, NTEST, rng)}))
    srng = np.random.default_rng(5000 + seed)
    late = d[d.year >= 2024]
    stream = late.iloc[np.sort(srng.choice(len(late), NSTREAM, replace=False))]
    stream = stream.assign(_t=pd.to_datetime(stream.event_date)).sort_values("_t", kind="stable")
    rows, frows, orows = [], [], []
    for family, Tr, Ca, tests in designs:
        yc = Ca.y.values
        for mi, (mname, mdl) in enumerate(models(CAT, NUM, seed).items()):
            t0 = time.time(); mdl.fit(Tr[NUM + CAT], Tr.y.values); Pc = full_proba(mdl, Ca[NUM + CAT], K)
            pc_ = np.bincount(yc, minlength=K) / len(yc)
            for ti, (tname, Te) in enumerate(tests.items()):
                Pt = full_proba(mdl, Te[NUM + CAT], K); yt = Te.y.values
                pt_ = np.bincount(yt, minlength=K) / len(yt)
                for alpha in ALPHAS:
                    r2 = np.random.default_rng([seed, mi, ti, int(alpha * 100), len(tname)])
                    sets = extended_methods(Pc, yc, Pt, alpha, K, r2, shift_remedies=True)
                    sets["W-LAC(oracle)"] = weighted_lac(Pc, yc, Pt, alpha, pt_ / np.maximum(pc_, 1e-12))
                    for meth, C in sets.items():
                        r = evaluate_sets(C, yt, K); cov = C[np.arange(len(yt)), yt]
                        r["drone_cov"] = cov[yt == 0].mean() if (yt == 0).sum() >= 5 else np.nan
                        rows.append(dict(seed=seed, family=family, test=tname, model=mname, alpha=alpha, method=meth,
                                         acc=(Pt.argmax(1) == yt).mean(), **r))
                    for r in evaluate2(Pc, yc, Pt, yt, alpha, K, np.random.default_rng([seed, mi, ti, int(alpha * 100), 9])):
                        frows.append(dict(seed=seed, model=mname, test=tname, alpha=alpha,
                                          acc=(Pt.argmax(1) == yt).mean(), **r))
            if family == "temporal":
                Ps = full_proba(mdl, stream[NUM + CAT], K); ys = stream.y.values
                month = stream._t.dt.to_period("M").astype(str).values
                ur = np.random.default_rng([seed, mi, 77]); Uc, Us = ur.random(len(yc)), ur.random(len(ys))
                for fam in ["LAC", "APS"]:
                    if fam == "LAC":
                        sc = 1 - Pc[np.arange(len(yc)), yc]; Sall = 1 - Ps
                    else:
                        sc = aps_all(Pc, Uc)[np.arange(len(yc)), yc]; Sall = aps_all(Ps, Us)
                    Strue = Sall[np.arange(len(ys)), ys]
                    for alpha in ALPHAS:
                        q0 = qhat(sc, alpha)
                        cal_perm = sc[np.random.default_rng(seed).permutation(len(sc))]
                        qs = {"STATIC": np.full(len(ys), q0), "ACI": oc.run_aci(Strue, sc, alpha),
                              "QT": oc.run_qt(Strue, q0, alpha), "PID": oc.run_pid(Strue, q0, alpha),
                              "Decay-QT": oc.run_decay(Strue, q0, alpha), "SAOCP": oc.run_saocp(Strue, cal_perm, alpha)}
                        for meth, q in qs.items():
                            C = Sall <= q[:, None]; cov = C[np.arange(len(ys)), ys]
                            mc = pd.Series(cov).groupby(month).mean()
                            orows.append(dict(seed=seed, model=mname, family=fam, alpha=alpha, method=meth,
                                              coverage=cov.mean(), size=C.sum(1).mean(),
                                              drone_cov=cov[ys == 0].mean(), min_month=mc.min(),
                                              share_months_below=(mc < 1 - alpha - 0.05).mean(),
                                              cov_2024=cov[stream.year.values == 2024].mean(),
                                              cov_2025=cov[stream.year.values == 2025].mean()))
            print(seed, family, mname, f"{time.time()-t0:.0f}s", flush=True)
    for sub, rr in [("ext", rows), ("forecast2", frows), ("online", orows)]:
        os.makedirs(f"acled/{sub}", exist_ok=True)
        pd.DataFrame(rr).to_csv(f"acled/{sub}/seed{seed}.csv", index=False)


if __name__ == "__main__":
    sd = int(sys.argv[1]); lock = f"acled/.lock{sd}"
    if os.path.exists(f"acled/ext/seed{sd}.csv") or os.path.exists(lock):
        sys.exit(0)
    os.makedirs("acled", exist_ok=True); open(lock, "w").close()
    run(sd)
