"""Adds the PAC label-shift sets of Si et al. (2024) (pac_ci.py) to the ACLED designs of run_acled_ext.py:
the same draws, the same fitted models and the same calibration and test events. LAC coverage is
recomputed as a check against acled/ext. Usage: python run_acled_pac.py <seed> ; writes acled/pac/seed<seed>.csv"""
import sys, os, warnings, numpy as np, pandas as pd
from run_cp import models, full_proba, evaluate_sets, qhat, lac_scores
from run_acled import load, samp, NUM, CAT, CLASSES, NTR, NCAL, NTEST, ALPHAS, GEO
from pac_ci import pac_ci_lac
warnings.filterwarnings("ignore")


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
    rows = []
    for family, Tr, Ca, tests in designs:
        yc = Ca.y.values
        for mi, (mname, mdl) in enumerate(models(CAT, NUM, seed).items()):
            mdl.fit(Tr[NUM + CAT], Tr.y.values); Pc = full_proba(mdl, Ca[NUM + CAT], K)
            for ti, (tname, Te) in enumerate(tests.items()):
                Pt = full_proba(mdl, Te[NUM + CAT], K); yt = Te.y.values
                for alpha in ALPHAS:
                    C_lac = (1 - Pt) <= qhat(lac_scores(Pc, yc), alpha)
                    C, fb = pac_ci_lac(Pc, yc, Pt, alpha, K, np.random.default_rng([seed, mi, ti, int(alpha * 100), 11]))
                    for meth, S in [("LAC-check", C_lac), ("W-LAC(PAC-CI)", C)]:
                        r = evaluate_sets(S, yt, K); cov = S[np.arange(len(yt)), yt]
                        rows.append(dict(seed=seed, family=family, test=tname, model=mname, alpha=alpha, method=meth,
                                         drone_cov=cov[yt == 0].mean(), fallback=fb, full_set=float((S.sum(1) == K).mean()), **r))
        print(seed, family, flush=True)
    os.makedirs("acled/pac", exist_ok=True)
    pd.DataFrame(rows).to_csv(f"acled/pac/seed{seed}.csv", index=False)


if __name__ == "__main__":
    run(int(sys.argv[1]))
