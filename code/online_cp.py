"""Online conformal methods for the ACLED event stream (labels revealed after each prediction).
All methods track the threshold q_t of a fixed score (LAC or APS) and include y iff s(x,y) <= q_t.
  STATIC   split conformal threshold from the 2022-2023 calibration set (no update)
  ACI      adaptive conformal inference, Gibbs and Candes (2021): alpha_t <- alpha_t + g(alpha - err_t),
           q_t = calibration quantile at level 1 - alpha_t
  QT       quantile tracking (P control), Angelopoulos, Candes and Tibshirani (2023): q <- q + eta(err - alpha)
  PID      quantile tracking with a saturating integrator (conformal PID control, same paper, without a
           scorecaster): q_t = q_P + r(sum_t (err - alpha)), r(x) = K_I tan(x log(t) / (t C_sat))
  DtACI-free decaying-step tracker, Angelopoulos, Barber and Bates (2024): eta_t = eta_0 t^(-1/2 - eps)
  SAOCP    strongly adaptive online conformal prediction, Bhatnagar et al. (2023): experts started at
           every step with geometric lifetimes run scale-free online gradient descent on the pinball loss
           and are combined by coin betting (strongly adaptive online learning)
"""
import numpy as np


def run_static(S_true, S_all, q0, alpha):
    return np.full(len(S_true), q0)


def run_aci(S_true, cal, alpha, gamma=0.005):
    n = len(S_true); q = np.empty(n); a = alpha; cs = np.sort(cal); m = len(cs)
    for t in range(n):
        lev = np.clip(1 - a, 0, 1)
        q[t] = np.inf if lev >= 1 else (-np.inf if lev <= 0 else cs[min(m - 1, int(np.ceil((m + 1) * lev)) - 1)])
        err = float(S_true[t] > q[t]); a = a + gamma * (alpha - err)
    return q


def run_qt(S_true, q0, alpha, eta=0.01):
    n = len(S_true); q = np.empty(n); qt = q0
    for t in range(n):
        q[t] = qt; err = float(S_true[t] > qt); qt = qt + eta * (err - alpha)
    return q


def run_pid(S_true, q0, alpha, eta=0.01, KI=0.1, Csat=5.0):
    n = len(S_true); q = np.empty(n); qp = q0; integ = 0.0
    for t in range(n):
        tt = t + 1
        x = integ * np.log(tt + 1) / (tt * Csat) if tt > 1 else 0.0
        r = KI * np.tan(np.clip(x, -1.4, 1.4))
        q[t] = qp + r
        err = float(S_true[t] > q[t]); qp = qp + eta * (err - alpha); integ += err - alpha
    return q


def run_decay(S_true, q0, alpha, eta0=0.05, eps=0.1):
    n = len(S_true); q = np.empty(n); qt = q0
    for t in range(n):
        q[t] = qt; err = float(S_true[t] > qt)
        qt = qt + eta0 * (t + 1) ** (-0.5 - eps) * (err - alpha)
    return q


def _pinball(y, yhat, q):
    d = y - yhat
    return max(q * d, (q - 1) * d)


def _pinball_grad(y, yhat, q):
    return -q if y > yhat else (1 - q)


class _OGD:
    """port of the expert of the reference SAOCP implementation (salesforce/online_conformal,
    Apache-2.0): scale-free OGD with a finite lifetime (Hazan and Seshadhri geometric covering)."""
    def __init__(self, t, scale, alpha, yhat_0, g=8):
        self.scale, self.base_lr, self.alpha, self.yhat, self.grad_norm = scale, scale / np.sqrt(3), alpha, yhat_0, 0.0
        u = 0
        while t % 2 == 0:
            t //= 2; u += 1
        self.lifetime = g * 2 ** u; self.z = 0.0; self.wz = 0.0; self.s_t = 0

    @property
    def expired(self):
        return self.s_t > self.lifetime

    @property
    def w(self):
        return 0.0 if self.s_t == 0 else self.z / self.s_t * (1 + self.wz)

    def update(self, y, meta_loss):
        w = self.w
        g = np.clip((meta_loss - _pinball(y, self.yhat, 1 - self.alpha)) / self.scale / max(self.alpha, 1 - self.alpha),
                    -1 * (w > 0), 1)
        self.z += g; self.wz += g * w; self.s_t += 1
        gr = _pinball_grad(y, self.yhat, 1 - self.alpha); self.grad_norm += gr ** 2
        if self.grad_norm:
            self.yhat = max(0.0, self.yhat - self.base_lr / np.sqrt(self.grad_norm) * gr)


def run_saocp(S_true, cal, alpha, g=8):
    """SAOCP (Bhatnagar et al. 2023): CBCE coin-betting meta-algorithm over _OGD experts; warm-started
    on the calibration scores as in the reference implementation."""
    scale = max(1e-6, float(np.max(np.abs(cal)))) * np.sqrt(3)
    experts, T = {}, [1]

    def predict():
        prior = {t: 1 / (t ** 2 * (1 + np.floor(np.log2(t)))) for t in experts}
        zz = sum(prior.values()); prior = {t: v / zz for t, v in prior.items()}
        p = {t: prior[t] * max(0, e.w) for t, e in experts.items()}; sp = sum(p.values())
        p = {t: v / sp for t, v in p.items()} if sp > 0 else prior
        return sum(p[t] * e.yhat for t, e in experts.items()) if experts else 0.0

    def step(s):
        s_hat = predict()
        for t in [k for k, v in experts.items() if v.expired]:
            experts.pop(t)
        experts[T[0]] = _OGD(T[0], scale, alpha, s_hat, g)
        meta = _pinball(s, predict(), 1 - alpha)
        for e in experts.values():
            e.update(s, meta)
        T[0] += 1

    for s in cal:
        step(s)
    q = np.empty(len(S_true))
    for i, s in enumerate(S_true):
        q[i] = predict(); step(s)
    return q
