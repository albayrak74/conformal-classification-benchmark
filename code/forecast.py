"""Label-free coverage forecasting and test-time recalibration of split conformal classifiers.

Given a labelled calibration set (Pc, yc) and the unlabelled inputs of a deployment batch (Pt),
the functions below
  (i)  forecast the coverage that the stale conformal predictor will reach on the batch, and
  (ii) recalibrate its threshold for the batch,
with
  * NAIVE  - nominal level 1 - alpha (what the user implicitly assumes),
  * SELF   - the model's own expected coverage, mean of sum_{y in C(x)} p(y|x),
  * ATC    - average thresholded confidence (Garg et al. 2022) applied to coverage,
  * QTC    - quantile thresholded confidence (Yilmaz and Heckel 2022), recalibration only,
  * BBSE   - label-shift mixture: sum_y q(y) cov_cal(y), priors q by black-box shift estimation,
  * OSW    - output-space weighting (proposed): the calibration points are reweighted by the
             ratio of target to calibration frequencies of their model-output cell
             (predicted class x confidence quintile); the forecast is the weighted calibration
             coverage and the recalibration is weighted split conformal prediction
             (Tibshirani et al. 2019) with the cell ratio as likelihood ratio.
"""
import numpy as np
from run_cp import lac_scores, aps_all, qhat
from run_extra import bbse_weights

NB = 5  # confidence bins


def scores(P, y, fam, U):
    if fam == "LAC":
        return lac_scores(P, y)
    return aps_all(P, U)[np.arange(len(y)), y]


def all_scores(P, fam, U):
    return 1 - P if fam == "LAC" else aps_all(P, U)


def wquant(s, w, wtest, alpha):
    """weighted (1-alpha) quantile of calibration scores with mass wtest at +inf"""
    o = np.argsort(s); s, w = s[o], w[o]
    cw = np.cumsum(w) / (w.sum() + wtest)
    i = np.searchsorted(cw, 1 - alpha)
    return np.inf if i >= len(s) else s[i]


def cells(P, edges):
    b = np.clip(np.searchsorted(edges, P.max(1), side="right") - 1, 0, NB - 1)
    return P.argmax(1) * NB + b


def osw_ratio(Pc, Pt, K):
    edges = np.quantile(Pc.max(1), np.linspace(0, 1, NB + 1)); edges[0] = -np.inf
    cc, ct = cells(Pc, edges), cells(Pt, edges); M = K * NB
    nc = np.bincount(cc, minlength=M) + 0.5; nt = np.bincount(ct, minlength=M) + 0.5
    r = (nt / nt.sum()) / (nc / nc.sum())
    cap = np.quantile(r[cc], 0.99)
    r = np.minimum(r, cap)
    return r, cc, ct


def evaluate(Pc, yc, Pt, yt, alpha, K, rng):
    out = []
    Uc, Ut = rng.random(len(yc)), rng.random(len(Pt))
    wb = bbse_weights(Pc, yc, Pt, K)
    pc = np.bincount(yc, minlength=K) / len(yc)
    qprior = wb * pc; qprior = qprior / qprior.sum() if qprior.sum() > 0 else pc
    r, cc, ct = osw_ratio(Pc, Pt, K)
    conf_c, conf_t = Pc.max(1), Pt.max(1)
    for fam in ["LAC", "APS"]:
        sc = scores(Pc, yc, fam, Uc); St = all_scores(Pt, fam, Ut)
        q = qhat(sc, alpha)
        Cc = all_scores(Pc, fam, Uc) <= q; Ct = St <= q
        covc = sc <= q                      # calibration coverage indicators
        cov_true = Ct[np.arange(len(yt)), yt].mean()
        # ---- forecasts ----
        f = {"NAIVE": 1 - alpha}
        f["SELF"] = float((Pt * Ct).sum(1).mean())
        t = np.quantile(conf_c, 1 - covc.mean())          # ATC threshold: P_cal(conf > t) = cal coverage
        f["ATC"] = float((conf_t > t).mean())
        ccov = np.array([covc[yc == k].mean() if (yc == k).any() else 1 - alpha for k in range(K)])
        f["BBSE"] = float((qprior * ccov).sum())
        wc = r[cc]; f["OSW"] = float((wc * covc).sum() / wc.sum())
        for k, v in f.items():
            out.append(dict(family=fam, kind="forecast", estimator=k, value=v, true=cov_true))
        # ---- recalibration ----
        sets = {"STALE": Ct}
        # QTC (Yilmaz and Heckel): beta = min(QTC-T, QTC-S)
        bt = np.mean(conf_c < np.quantile(conf_t, alpha))
        bs = 1 - np.mean(conf_t < np.quantile(conf_c, 1 - alpha))
        beta = float(np.clip(min(bt, bs), 1e-4, 0.999))
        sets["QTC"] = St <= qhat(sc, beta)
        # BBSE label-shift weighting (candidate-label dependent test mass)
        C = np.zeros_like(Pt, dtype=bool); w = wb[yc]
        for k in range(K):
            C[:, k] = St[:, k] <= wquant(sc, w, wb[k], alpha)
        sets["BBSE"] = C
        # OSW: weighted CP with the output-cell ratio; one threshold per target cell
        C = np.zeros_like(Pt, dtype=bool)
        for cell in np.unique(ct):
            m = ct == cell
            C[m] = St[m] <= wquant(sc, wc, r[cell], alpha)
        sets["OSW"] = C
        for k, C in sets.items():
            cv = C[np.arange(len(yt)), yt]
            out.append(dict(family=fam, kind="recal", estimator=k, value=float(cv.mean()), true=cov_true,
                            size=float(C.sum(1).mean())))
    return out
