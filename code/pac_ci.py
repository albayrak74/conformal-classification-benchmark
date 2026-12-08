"""PAC prediction sets under label shift following Si et al. (ICLR 2024), applied to the LAC score.
1. The calibration set is split in half. On the first half the joint confusion matrix
   C_ij = P(yhat = i, y = j) is estimated; on the unlabelled target batch the distribution
   q_i = P_target(yhat = i). Every entry gets a Clopper-Pearson interval (Bonferroni over the
   K^2 + K entries, total level delta/2).
2. The importance weights w = C^{-1} q are bounded over all C and q in their intervals. Si et al.
   use interval Gaussian elimination (solver="ige"); here the bounds are by default computed exactly
   by linear programming (solver="lp"), using the Oettli-Prager characterisation of the solution set
   for non-negative w, which gives narrower intervals. Weights are capped at 1/p_j; if the
   problem is infeasible, the interval falls back to [0, 1/p_j].
3. Rejection sampling on the second half: a point with label y and V ~ U(0,1) is accepted if
   V <= w_lo(y)/b, uncertain if w_lo(y)/b < V <= w_hi(y)/b, b = max_j w_hi(j).
4. PAC threshold: the smallest LAC threshold whose number of uncovered sampled points e satisfies
   e <= k*(n), where k*(n) is the largest k with Binom(k; n, alpha) <= delta/2 and n is the sample
   size; uncertain points are resolved in the worst case (included when uncovered, excluded when
   covered). Coverage is training-conditional: >= 1 - alpha with probability >= 1 - delta."""
import numpy as np
from scipy.stats import beta, binom


def cp_interval(k, n, d):
    lo = beta.ppf(d / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - d / 2, k + 1, n - k) if k < n else 1.0
    return lo, hi


def _imul(a, b):
    p = np.array([a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]])
    return p.min(), p.max()


def _idiv(a, b):
    if b[0] <= 0 <= b[1]:
        return None
    return _imul(a, (1 / b[1], 1 / b[0]))


def interval_solve(Clo, Chi, qlo, qhi):
    """naive interval Gaussian elimination without pivoting; returns (wlo, whi) or None"""
    K = len(qlo)
    A = [[(Clo[i, j], Chi[i, j]) for j in range(K)] for i in range(K)]
    b = [(qlo[i], qhi[i]) for i in range(K)]
    for k in range(K):
        for i in range(k + 1, K):
            f = _idiv(A[i][k], A[k][k])
            if f is None:
                return None
            for j in range(k, K):
                t = _imul(f, A[k][j]); A[i][j] = (A[i][j][0] - t[1], A[i][j][1] - t[0])
            t = _imul(f, b[k]); b[i] = (b[i][0] - t[1], b[i][1] - t[0])
    w = [None] * K
    for i in range(K - 1, -1, -1):
        s = b[i]
        for j in range(i + 1, K):
            t = _imul(A[i][j], w[j]); s = (s[0] - t[1], s[1] - t[0])
        w[i] = _idiv(s, A[i][i])
        if w[i] is None:
            return None
    w = np.array(w)
    return w[:, 0], w[:, 1]


def lp_bounds(Clo, Chi, qlo, qhi, wmax):
    """exact bounds of {w >= 0 : C w = q for some C in [Clo, Chi], q in [qlo, qhi]}: for non-negative
    w this set is {w >= 0 : Clo w <= qhi, Chi w >= qlo} (Oettli-Prager); each w_j is minimised and
    maximised by linear programming, with w_j <= 1/p_j"""
    from scipy.optimize import linprog
    K = len(qlo); A = np.vstack([Clo, -Chi]); b = np.concatenate([qhi, -qlo]); bnd = [(0, u) for u in wmax]
    lo, hi = np.zeros(K), wmax.copy()
    for j in range(K):
        c = np.zeros(K); c[j] = 1
        r = linprog(c, A_ub=A, b_ub=b, bounds=bnd, method="highs")
        if r.status != 0:
            return None
        lo[j] = r.fun
        r = linprog(-c, A_ub=A, b_ub=b, bounds=bnd, method="highs")
        hi[j] = -r.fun if r.status == 0 else wmax[j]
    return lo, hi


def pac_ci_lac(Pc, yc, Pt, alpha, K, rng, delta=0.1, solver="lp"):
    n = len(yc); perm = rng.permutation(n); ia, ib = perm[: n // 2], perm[n // 2:]
    yh_a, ya = Pc[ia].argmax(1), yc[ia]; yh_t = Pt.argmax(1); na, m = len(ia), len(Pt)
    dw = delta / 2 / (K * K + K)
    cnt = np.zeros((K, K)); np.add.at(cnt, (yh_a, ya), 1)
    Clo, Chi = np.zeros((K, K)), np.zeros((K, K))
    for i in range(K):
        for j in range(K):
            Clo[i, j], Chi[i, j] = cp_interval(int(cnt[i, j]), na, dw)
    qc = np.bincount(yh_t, minlength=K); qlo, qhi = np.array([cp_interval(int(c), m, dw) for c in qc]).T
    p = np.maximum(np.bincount(ya, minlength=K) / na, 1 / na)
    wmax = 1 / p
    sol = lp_bounds(Clo, Chi, qlo, qhi, wmax) if solver == "lp" else interval_solve(Clo, Chi, qlo, qhi)
    if sol is None:
        wlo, whi = np.zeros(K), wmax.copy(); fallback = True
    else:
        wlo, whi = np.clip(sol[0], 0, wmax), np.clip(sol[1], 0, wmax); fallback = False
        whi = np.maximum(whi, wlo)
    bmax = whi.max()
    yb = yc[ib]; sb = 1 - Pc[ib, yb]
    V = rng.random(len(ib)) * bmax
    acc = V <= wlo[yb]; unc = (V > wlo[yb]) & (V <= whi[yb])
    # worst case over the uncertain points (Park et al., 2022; Si et al., 2024): an uncertain point
    # counts as a sampled error if it is not covered and is left out of the sample if it is covered
    s_acc, s_unc = np.sort(sb[acc]), np.sort(sb[unc])
    cand = np.unique(np.concatenate([s_acc, s_unc, [1.0]]))
    na_, nu_ = len(s_acc), len(s_unc)
    e_acc = na_ - np.searchsorted(s_acc, cand, side="right")
    e_unc = nu_ - np.searchsorted(s_unc, cand, side="right")
    nn = na_ + e_unc; err = e_acc + e_unc
    q = 1.0
    for t, e, m_ in zip(cand, err, nn):
        if m_ == 0:
            continue
        ks = np.arange(m_ + 1); ok = binom.cdf(ks, m_, alpha) <= delta / 2
        if ok.any() and e <= ks[ok].max():
            q = t; break
    return (1 - Pt) <= q, fallback
