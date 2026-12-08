"""Extended label-free monitoring baselines (revision). Adds to forecast.evaluate:
  COT     confidence optimal transport, Lu et al. (NeurIPS 2023): optimal transport between the
          batch probability vectors and the calibration label distribution (cost: total variation
          between p(x) and the one-hot label); the transport plan gives soft pseudo-labels, from which
          (i) the error estimate of the original method and (ii) a coverage forecast are computed.
  LEAP    linear-equation accuracy/coverage prediction under prior shift, Volpi et al. (Mach Learn
          2025), with target priors from the EM/SLD quantifier: sum_y q(y) cov_cal(y).
  MaNo    normalised matrix norm of the probability matrix, Xie et al. (NeurIPS 2024), p = 4.
  NUC     prediction-matrix nuclear norm (confidence and dispersity), Deng et al. (ICML 2023).
  ENT     mean prediction entropy; AC mean max-probability (simple confidence proxies).
  ECP     entropy-scaled recalibration of LAC, Kasa et al. (UAI 2025).
Accuracy proxies are returned as source-minus-batch drops so that larger values mean "warn".
"""
import numpy as np
from scipy.optimize import linprog
from run_cp import qhat, lac_scores
from forecast import evaluate as evaluate_base, all_scores, scores
from extended import em_priors, entropy, ecp_lac


def cot_plan(Pt, yc, K, maxn=1500, rng=None):
    n = len(Pt); idx = np.arange(n)
    if n > maxn:
        idx = (rng or np.random.default_rng(0)).choice(n, maxn, replace=False)
    P = Pt[idx]; m = len(P)
    p = np.bincount(yc, minlength=K) / len(yc)
    cap = p * m                                   # column marginals (mass of each source label)
    cost = 0.5 * (np.abs(P[:, :, None] - np.eye(K)[None, :, :]).sum(1))   # m x K, TV to one-hot
    import ot                                  # exact network-simplex OT (same optimum as an LP solver)
    pi = ot.emd(np.ones(m), cap, cost, numItermax=10 ** 7)
    return idx, pi, float((pi * cost).sum() / m)


def proxies(P):
    n, K = P.shape
    mano = (np.mean(P ** 4)) ** 0.25
    nuc = np.linalg.norm(P, ord="nuc") / np.sqrt(n * min(n, K))
    return dict(MaNo=mano, NUC=nuc, ENT=-entropy(P).mean(), AC=P.max(1).mean())


def evaluate2(Pc, yc, Pt, yt, alpha, K, rng):
    out = evaluate_base(Pc, yc, Pt, yt, alpha, K, rng)
    Uc, Ut = rng.random(len(yc)), rng.random(len(Pt))
    w_em = em_priors(Pc, yc, Pt, K); p0 = np.bincount(yc, minlength=K) / len(yc)
    q_em = w_em * p0; q_em = q_em / q_em.sum()
    idx, pi, cot_err = cot_plan(Pt, yc, K, rng=rng)
    pc_src, pt_src = proxies(Pc), proxies(Pt)
    acc_true = float((Pt.argmax(1) == yt).mean()); acc_cal = float((Pc.argmax(1) == yc).mean())
    for fam in ["LAC", "APS"]:
        sc = scores(Pc, yc, fam, Uc); St = all_scores(Pt, fam, Ut)
        q = qhat(sc, alpha); Ct = St <= q; covc = sc <= q
        cov_true = Ct[np.arange(len(yt)), yt].mean()
        ccov = np.array([covc[yc == k].mean() if (yc == k).any() else 1 - alpha for k in range(K)])
        f = {"LEAP": float((q_em * ccov).sum()),
             "COT": float((pi * Ct[idx]).sum() / len(idx))}
        for k, v in f.items():
            out.append(dict(family=fam, kind="forecast", estimator=k, value=v, true=cov_true))
        # accuracy-type signals (source minus batch; larger = more alarming)
        sig = {"COT-err": cot_err - (1 - acc_cal)}
        for k in pc_src:
            sig[k] = pc_src[k] - pt_src[k]
        for k, v in sig.items():
            out.append(dict(family=fam, kind="signal", estimator=k, value=float(v), true=cov_true,
                            acc_true=acc_true))
        if fam == "LAC":
            C = ecp_lac(Pc, yc, Pt, alpha)
            cv = C[np.arange(len(yt)), yt]
            out.append(dict(family=fam, kind="recal", estimator="ECP", value=float(cv.mean()), true=cov_true,
                            size=float(C.sum(1).mean())))
    return out
