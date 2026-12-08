"""Extended comparison for the revision: recent set constructions, label-shift remedies and
label-free monitoring baselines, all applied post hoc to stored class-probability matrices.

Set constructions (calibrated on the same calibration set as the basic procedures)
  SAPS      Huang et al. (ICML 2024): score u*pmax for the top label, pmax+(rank-2+u)*lam otherwise;
            lam chosen on a tuning part of the calibration set (smallest mean set size).
  RC3P      Shi et al. (NeurIPS 2024): class-wise thresholds on the LAC score restricted to labels
            whose rank does not exceed a class-wise rank bound k_y (smallest k with class-wise
            top-k error below alpha on the calibration set).
  CCP       clustered conformal prediction, Ding et al. (NeurIPS 2023): classes are grouped by the
            quantiles of their score distributions on a clustering part of the calibration set and
            one threshold is calibrated per cluster; rare classes go to a null (marginal) cluster.
  ERAPS     entropy-reweighted APS, Luo and Colombo (COPA 2024): logits divided by H(x)*T, with T
            chosen on the tuning part.
  TS-APS    APS after temperature scaling fitted by log-loss (Dabah and Tirer, ICML 2025, study the
            effect of temperature scaling on conformal sets).
  ConfTS-APS APS after a temperature chosen to minimise set size on the tuning part (in the spirit of
            Xi et al., TMLR 2025, who tune the temperature for efficiency rather than calibration).
Label-shift remedies (target priors estimated from the unlabelled shifted test inputs)
  W-LAC(EM) weighted LAC with priors from the EM / SLD quantifier (Saerens et al. 2002), the prior
            estimator recommended in recent quantification benchmarks.
  W-LAC(PAC) a bootstrap approximation of the PAC label-shift prediction sets of Si et al. (ICLR 2024):
            the threshold of each candidate label is the (1-delta) upper bootstrap quantile of the
            BBSE-weighted threshold, delta = 0.1.
  RV-LAC    robust validation, Cauchois et al. (JASA 2024): the conformal level is raised to the
            worst case over a KL ball whose radius is the KL divergence between the BBSE-estimated
            target priors and the calibration priors.
  ECP-LAC   entropy-scaled CP, Kasa et al. (UAI 2025): the LAC (probability) score is multiplied by
            max(1, u), u = (1-alpha) quantile of the prediction entropy on the unlabelled batch.
Tuning parts use 30% of the calibration set; the remaining 70% is used for calibration.
"""
import numpy as np
from scipy.optimize import minimize_scalar, brentq
from run_cp import lac_scores, aps_all, qhat
from run_extra import bbse_weights, weighted_lac, mondrian_aps

TUNE = 0.3


def split_tune(n, rng):
    p = rng.permutation(n); m = int(round(TUNE * n))
    return p[:m], p[m:]


# ---------- SAPS ----------
def saps_all(P, U, lam):
    n, K = P.shape
    order = np.argsort(-P, axis=1)
    rank = np.empty_like(order); np.put_along_axis(rank, order, np.arange(1, K + 1)[None, :].repeat(n, 0), axis=1)
    pmax = P.max(1, keepdims=True)
    S = pmax + (rank - 2 + U[:, None]) * lam
    top = rank == 1
    S[top] = (U[:, None] * pmax).repeat(K, 1)[top]
    return S


def saps(Pc, yc, Pt, alpha, rng, Uc, Ut, lams=(0.01, 0.02, 0.05, 0.1, 0.2, 0.5)):
    it, ic = split_tune(len(yc), rng)
    best, bl = np.inf, lams[0]
    for lam in lams:
        s = saps_all(Pc[ic], Uc[ic], lam)[np.arange(len(ic)), yc[ic]]
        q = qhat(s, alpha)
        sz = (saps_all(Pc[it], Uc[it], lam) <= q).sum(1).mean()
        if sz < best: best, bl = sz, lam
    s = saps_all(Pc[ic], Uc[ic], bl)[np.arange(len(ic)), yc[ic]]
    return saps_all(Pt, Ut, bl) <= qhat(s, alpha)


# ---------- RC3P ----------
def ranks_of(P):
    order = np.argsort(-P, axis=1); r = np.empty_like(order)
    np.put_along_axis(r, order, np.arange(1, P.shape[1] + 1)[None, :].repeat(len(P), 0), axis=1)
    return r


def rc3p(Pc, yc, Pt, alpha, K):
    rc, rt = ranks_of(Pc), ranks_of(Pt)
    ry = rc[np.arange(len(yc)), yc]; s = 1 - Pc[np.arange(len(yc)), yc]
    C = np.zeros_like(Pt, dtype=bool)
    for k in range(K):
        m = yc == k
        if not m.any():
            C[:, k] = True; continue
        kk = K
        for j in range(1, K + 1):
            if np.mean(ry[m] > j) < alpha:
                kk = j; break
        sk = np.where(ry[m] <= kk, s[m], np.inf)
        q = qhat(sk, alpha)
        C[:, k] = ((1 - Pt[:, k]) <= q) & (rt[:, k] <= kk)
    return C


# ---------- clustered CP ----------
def clustered(Pc, yc, Pt, alpha, K, rng):
    from sklearn.cluster import KMeans
    it, ic = split_tune(len(yc), rng)
    s_all = 1 - Pc[np.arange(len(yc)), yc]
    nmin = int(np.ceil(1 / alpha)) - 1
    emb, cls = [], []
    for k in range(K):
        sk = s_all[it][yc[it] == k]
        if len(sk) >= 5 and (yc[ic] == k).sum() >= nmin:
            emb.append(np.quantile(sk, [0.5, 0.6, 0.7, 0.8, 0.9])); cls.append(k)
    lab = -np.ones(K, int)
    M = max(1, int(np.ceil(len(cls) / 2)))
    if len(cls) >= 2:
        km = KMeans(n_clusters=M, n_init=10, random_state=0).fit(np.array(emb))
        lab[cls] = km.labels_
    elif len(cls) == 1:
        lab[cls] = 0
    sc, yy = s_all[ic], yc[ic]
    q_null = qhat(sc, alpha)
    C = np.zeros_like(Pt, dtype=bool)
    for k in range(K):
        if lab[k] < 0:
            q = q_null
        else:
            mem = np.isin(yy, np.where(lab == lab[k])[0])
            q = qhat(sc[mem], alpha) if mem.sum() else q_null
        C[:, k] = (1 - Pt[:, k]) <= q
    return C


# ---------- temperature / entropy reweighting ----------
def temper(P, T):
    z = np.log(P) / T; z -= z.max(1, keepdims=True); e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def entropy(P):
    return -(P * np.log(P)).sum(1)


def entropy_temper(P, T):
    h = np.maximum(entropy(P), 1e-3)
    z = np.log(P) / (h[:, None] * T); z -= z.max(1, keepdims=True); e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def aps_on(Pc, yc, Pt, alpha, Uc, Ut):
    s = aps_all(Pc, Uc)[np.arange(len(yc)), yc]
    return aps_all(Pt, Ut) <= qhat(s, alpha)


TGRID = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0)


def size_tuned(Pc, yc, Pt, alpha, rng, Uc, Ut, transform, grid=TGRID):
    it, ic = split_tune(len(yc), rng)
    best, bT = np.inf, grid[0]
    for T in grid:
        Ccal = aps_on(transform(Pc[ic], T), yc[ic], transform(Pc[it], T), alpha, Uc[ic], Uc[it])
        sz = Ccal.sum(1).mean()
        if sz < best: best, bT = sz, T
    return aps_on(transform(Pc[ic], bT), yc[ic], transform(Pt, bT), alpha, Uc[ic], Ut), bT


def ts_nll(Pc, yc, Pt, alpha, rng, Uc, Ut):
    it, ic = split_tune(len(yc), rng)
    f = lambda lt: -np.log(temper(Pc[it], np.exp(lt))[np.arange(len(it)), yc[it]] + 1e-12).mean()
    T = float(np.exp(minimize_scalar(f, bounds=(-3, 3), method="bounded").x))
    return aps_on(temper(Pc[ic], T), yc[ic], temper(Pt, T), alpha, Uc[ic], Ut)


# ---------- label-shift remedies ----------
def em_priors(Pc, yc, Pt, K, iters=200, tol=1e-8):
    """Saerens, Latinne and Decaestecker (2002) EM prior adjustment (SLD)."""
    p0 = np.bincount(yc, minlength=K) / len(yc); p0 = np.clip(p0, 1e-6, None)
    q = p0.copy()
    for _ in range(iters):
        R = Pt * (q / p0)[None, :]; R /= R.sum(1, keepdims=True)
        qn = R.mean(0)
        if np.abs(qn - q).max() < tol: q = qn; break
        q = qn
    return q / p0  # importance weights q/p


def pac_weighted_lac(Pc, yc, Pt, alpha, K, rng, B=100, delta=0.1):
    """bootstrap approximation of PAC label-shift sets: per-label threshold at the upper
    (1-delta) bootstrap quantile of the BBSE-weighted threshold"""
    s = lac_scores(Pc, yc); thr = np.zeros((B, K))
    for b in range(B):
        ic = rng.integers(0, len(yc), len(yc)); itt = rng.integers(0, len(Pt), len(Pt))
        w = bbse_weights(Pc[ic], yc[ic], Pt[itt], K)
        sb, wb = s[ic], w[yc[ic]]; o = np.argsort(sb); sb, wb = sb[o], wb[o]; cw = np.cumsum(wb)
        for k in range(K):
            tot = cw[-1] + w[k]
            if tot <= 0: thr[b, k] = np.inf; continue
            j = np.searchsorted(cw, (1 - alpha) * tot, side="left")
            thr[b, k] = sb[j] if j < len(sb) else np.inf
    t = np.quantile(thr, 1 - delta, axis=0)
    return (1 - Pt) <= t[None, :]


def kl_bern(a, b):
    a = np.clip(a, 1e-12, 1 - 1e-12); b = np.clip(b, 1e-12, 1 - 1e-12)
    return a * np.log(a / b) + (1 - a) * np.log((1 - a) / (1 - b))


def rv_level(alpha, rho):
    """Cauchois et al.: smallest calibration level beta such that the worst-case coverage over
    the KL ball of radius rho is >= 1 - alpha, i.e. g(beta) = inf{z: KL(beta||z) <= rho} >= 1-alpha"""
    if rho <= 0: return 1 - alpha
    def g(beta):
        if kl_bern(beta, 1e-12) <= rho: return 0.0
        return brentq(lambda z: kl_bern(beta, z) - rho, 1e-12, beta) if beta > 1e-12 else 0.0
    if g(1 - 1e-9) < 1 - alpha: return 1.0
    return brentq(lambda b: g(b) - (1 - alpha), 1 - alpha, 1 - 1e-9)


def robust_lac(Pc, yc, Pt, alpha, K):
    w = bbse_weights(Pc, yc, Pt, K); p = np.bincount(yc, minlength=K) / len(yc)
    q = w * p; q = q / q.sum() if q.sum() > 0 else p
    m = q > 0
    rho = float(np.sum(q[m] * np.log(q[m] / np.clip(p[m], 1e-12, None))))
    beta = rv_level(alpha, rho)
    thr = qhat(lac_scores(Pc, yc), 1 - beta) if beta < 1 else np.inf
    return (1 - Pt) <= thr, rho


def ecp_lac(Pc, yc, Pt, alpha):
    q = qhat(lac_scores(Pc, yc), alpha)       # include y iff p_y >= 1 - q
    u = max(1.0, float(np.quantile(entropy(Pt), 1 - alpha)))
    return Pt * u >= 1 - q


def extended_methods(Pc, yc, Pt, alpha, K, rng, shift_remedies=False):
    """returns dict name -> boolean set matrix for the test inputs Pt"""
    Pc = Pc.astype(float); Pt = Pt.astype(float)
    Uc, Ut = rng.random(len(yc)), rng.random(len(Pt))
    out = {}
    q = qhat(lac_scores(Pc, yc), alpha); out["LAC"] = (1 - Pt) <= q
    Cm = np.zeros_like(Pt, dtype=bool); sc = lac_scores(Pc, yc)
    for k in range(K):
        sk = sc[yc == k]; Cm[:, k] = (1 - Pt[:, k]) <= (qhat(sk, alpha) if len(sk) else 1.0)
    out["Mondrian-LAC"] = Cm
    out["APS"] = aps_on(Pc, yc, Pt, alpha, Uc, Ut)
    s = aps_all(Pc, Uc, 0.01, 1)[np.arange(len(yc)), yc]; out["RAPS"] = aps_all(Pt, Ut, 0.01, 1) <= qhat(s, alpha)
    out["Mondrian-APS"] = mondrian_aps(Pc, yc, Pt, alpha, K, Uc, Ut)
    out["SAPS"] = saps(Pc, yc, Pt, alpha, rng, Uc, Ut)
    out["RC3P"] = rc3p(Pc, yc, Pt, alpha, K)
    out["CCP"] = clustered(Pc, yc, Pt, alpha, K, rng)
    out["ERAPS"], _ = size_tuned(Pc, yc, Pt, alpha, rng, Uc, Ut, entropy_temper)
    out["TS-APS"] = ts_nll(Pc, yc, Pt, alpha, rng, Uc, Ut)
    out["ConfTS-APS"], _ = size_tuned(Pc, yc, Pt, alpha, rng, Uc, Ut, temper)
    out["ECP-LAC"] = ecp_lac(Pc, yc, Pt, alpha)
    if shift_remedies:
        out["W-LAC(BBSE)"] = weighted_lac(Pc, yc, Pt, alpha, bbse_weights(Pc, yc, Pt, K))
        out["W-LAC(EM)"] = weighted_lac(Pc, yc, Pt, alpha, em_priors(Pc, yc, Pt, K))
        out["W-LAC(PAC)"] = pac_weighted_lac(Pc, yc, Pt, alpha, K, rng)
        out["RV-LAC"], _ = robust_lac(Pc, yc, Pt, alpha, K)
    return out
