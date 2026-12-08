"""Additional procedures for the CC18 benchmark (same splits, learners and seeds as run_cp.py):
 - Mondrian-APS (class-conditional APS)
 - label-shift-weighted LAC with class priors estimated by black-box shift estimation (BBSE)
 - calibration-set-size sensitivity for LAC, Mondrian-LAC, APS
Usage: python run_extra.py <task_id> ; writes results_extra/<task_id>.csv
"""
import sys, os, time, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from run_cp import (load, models, full_proba, lac_scores, aps_all, qhat, evaluate_sets,
                    label_shift_idx, methods, prep, SEEDS, ALPHAS)
warnings.filterwarnings("ignore")


def mondrian_aps(Pc, yc, Pt, alpha, K, Uc, Ut):
    Sc = aps_all(Pc, Uc)[np.arange(len(yc)), yc]
    St = aps_all(Pt, Ut)
    C = np.zeros_like(Pt, dtype=bool)
    for k in range(K):
        sk = Sc[yc == k]
        C[:, k] = St[:, k] <= (qhat(sk, alpha) if len(sk) else 1.0)
    return C


def bbse_weights(Pc, yc, Pt_target, K):
    """Lipton et al. (2018): w = C^{-1} mu, C_ij = P(yhat=i, y=j) on calibration, mu_i = P(yhat=i) on target"""
    yh_c = Pc.argmax(1); yh_t = Pt_target.argmax(1)
    C = np.zeros((K, K))
    np.add.at(C, (yh_c, yc), 1.0); C /= len(yc)
    mu = np.bincount(yh_t, minlength=K) / len(yh_t)
    # the solution of C w = mu is already the importance ratio q(y)/p(y) (Lipton et al. 2018, Eq. 4)
    w = np.linalg.lstsq(C + 1e-6 * np.eye(K), mu, rcond=None)[0]
    return np.clip(w, 0, None)


def weighted_lac(Pc, yc, Pt, alpha, w):
    """label-shift weighted split conformal (Podkopaev & Ramdas 2021): for candidate label k the
    calibration score distribution is reweighted by w(y_i), with mass w(k) at +inf"""
    s = lac_scores(Pc, yc); o = np.argsort(s); s, wy = s[o], w[yc][o]
    cw = np.cumsum(wy); K = Pt.shape[1]
    C = np.zeros_like(Pt, dtype=bool)
    for k in range(K):
        tot = cw[-1] + w[k]
        if tot <= 0:
            C[:, k] = True; continue
        idx = np.searchsorted(cw, (1 - alpha) * tot, side="left")
        thr = s[idx] if idx < len(s) else np.inf
        C[:, k] = (1 - Pt[:, k]) <= thr
    return C


def run(tid):
    name, X, y, catcols, numcols = load(tid)
    K = int(y.max() + 1)
    rows = []
    def add(meth, scen, C, yy, seed, mname, alpha, extra=None):
        r = evaluate_sets(C, yy, K)
        rows.append(dict(task=tid, dataset=name, n=len(y), K=K, seed=seed, model=mname, alpha=alpha,
                         method=meth, scenario=scen, **(extra or {}), **r))
    for seed in SEEDS:
        rng = np.random.default_rng(1000 + seed)
        Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=seed)
        Xc, Xt, yc, yt = train_test_split(Xtmp, ytmp, test_size=0.5, stratify=ytmp, random_state=seed)
        pz = prep(catcols, numcols, True).fit(Xtr)
        Ztr, Zt = np.asarray(pz.transform(Xtr), float), np.asarray(pz.transform(Xt), float)
        u = np.linalg.svd(Ztr - Ztr.mean(0), full_matrices=False)[2][0]
        proj = (Zt - Ztr.mean(0)) @ u
        far = np.abs(proj) >= np.quantile(np.abs(proj), 0.75)
        for mname, mdl in models(catcols, numcols, seed).items():
            try:
                mdl.fit(Xtr, ytr)
            except Exception as e:
                print(name, mname, "fit failed", e); continue
            Pc, Pt = full_proba(mdl, Xc, K), full_proba(mdl, Xt, K)
            conf = Pt.max(1); hard = conf <= np.median(conf)
            Uc, Ut = rng.random(len(yc)), rng.random(len(yt))
            for alpha in ALPHAS:
                C = mondrian_aps(Pc, yc, Pt, alpha, K, Uc, Ut)
                add("Mondrian-APS", "exchangeable", C, yt, seed, mname, alpha)
                add("Mondrian-APS", "feature_tail", C[far], yt[far], seed, mname, alpha)
                add("Mondrian-APS", "hard_subpop", C[hard], yt[hard], seed, mname, alpha)
                # label shift: same shifted sample for all procedures
                idx = label_shift_idx(yt, K, rng, conc=1.0)
                Ps, ys_ = Pt[idx], yt[idx]
                base = methods(Pc, yc, Ps, alpha, K, rng)
                for m_ in ["LAC", "Mondrian-LAC", "APS", "RAPS"]:
                    add(m_, "label_shift_pair", base[m_], ys_, seed, mname, alpha)
                Uls = rng.random(len(idx))
                add("Mondrian-APS", "label_shift_pair", mondrian_aps(Pc, yc, Ps, alpha, K, Uc, Uls), ys_, seed, mname, alpha)
                w = bbse_weights(Pc, yc, Ps, K)
                add("LS-weighted LAC (BBSE)", "label_shift_pair", weighted_lac(Pc, yc, Ps, alpha, w), ys_, seed, mname, alpha)
                # oracle weights (true shifted priors / calibration priors): upper reference
                pt_ = np.bincount(ys_, minlength=K) / len(ys_); pc_ = np.bincount(yc, minlength=K) / len(yc)
                add("LS-weighted LAC (oracle)", "label_shift_pair",
                    weighted_lac(Pc, yc, Ps, alpha, pt_ / np.maximum(pc_, 1e-12)), ys_, seed, mname, alpha)
            # calibration-set size sensitivity (alpha = 0.10, exchangeable)
            for ncal in [100, 250, 500, 1000]:
                if ncal >= len(yc):
                    continue
                sub = rng.choice(len(yc), ncal, replace=False)
                b = methods(Pc[sub], yc[sub], Pt, 0.10, K, rng)
                for m_ in ["LAC", "Mondrian-LAC", "APS"]:
                    add(m_, "cal_size", b[m_], yt, seed, mname, 0.10, dict(ncal=ncal))
    pd.DataFrame(rows).to_csv(f"results_extra/{tid}.csv", index=False)
    return name


if __name__ == "__main__":
    os.makedirs("results_extra", exist_ok=True)
    tid = int(sys.argv[1]); t0 = time.time(); nm = run(tid)
    print(tid, nm, f"{time.time()-t0:.0f}s", flush=True)
