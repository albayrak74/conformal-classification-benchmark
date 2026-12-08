"""Large-scale empirical study of split conformal prediction for multiclass
pattern classification on OpenML-CC18.
Usage: python run_cp.py <task_id> ; writes results/<task_id>.csv
"""
import sys, os, time, warnings, json
import numpy as np, pandas as pd
import openml
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
warnings.filterwarnings("ignore")

MAXN = 10000
SEEDS = [0, 1, 2, 3, 4]
ALPHAS = [0.10, 0.05]


def load(tid):
    task = openml.tasks.get_task(tid, download_splits=False)
    ds = task.get_dataset()
    X, y, cat, names = ds.get_data(target=task.target_name, dataset_format="dataframe")
    y = LabelEncoder().fit_transform(y.astype(str))
    # drop classes with < 10 members (cannot be stratified into 3 parts)
    vc = pd.Series(y).value_counts()
    keep = np.isin(y, vc[vc >= 10].index)
    X, y = X.loc[keep].reset_index(drop=True), LabelEncoder().fit_transform(y[keep])
    if len(y) > MAXN:
        X, _, y, _ = train_test_split(X, y, train_size=MAXN, stratify=y, random_state=123)
        X = X.reset_index(drop=True)
    catcols = [c for c, b in zip(names, cat) if b and c in X.columns]
    numcols = [c for c in X.columns if c not in catcols]
    return ds.name, X, y, catcols, numcols


def prep(catcols, numcols, scale):
    num = [SimpleImputer(strategy="median")] + ([StandardScaler()] if scale else [])
    trans = [("num", make_pipeline(*num), numcols)]
    if catcols:
        trans.append(("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                           OneHotEncoder(handle_unknown="ignore", min_frequency=5,
                                                         sparse_output=False)), catcols))
    return ColumnTransformer(trans)


def models(catcols, numcols, seed):
    return {
        "LR": make_pipeline(prep(catcols, numcols, True),
                            LogisticRegression(max_iter=2000, C=1.0)),
        "RF": make_pipeline(prep(catcols, numcols, False),
                            RandomForestClassifier(n_estimators=300, min_samples_leaf=1,
                                                   n_jobs=1, random_state=seed)),
        "HGB": make_pipeline(prep(catcols, numcols, False),
                             HistGradientBoostingClassifier(max_iter=300, early_stopping=True,
                                                            random_state=seed)),
        "MLP": make_pipeline(prep(catcols, numcols, True),
                             MLPClassifier(hidden_layer_sizes=(128, 64), early_stopping=True,
                                           max_iter=300, random_state=seed)),
    }


# ---------- conformal score functions ----------
def full_proba(model, X, K):
    p = model.predict_proba(X)
    cls = model.classes_
    out = np.zeros((p.shape[0], K)); out[:, cls] = p
    return np.clip(out, 1e-12, 1)


def lac_scores(P, y):
    return 1 - P[np.arange(len(y)), y]


def aps_all(P, U, lam=0.0, kreg=0):
    """randomised APS / RAPS score for every label; returns n x K matrix"""
    n, K = P.shape
    order = np.argsort(-P, axis=1)
    Ps = np.take_along_axis(P, order, axis=1)
    cum = np.cumsum(Ps, axis=1)
    ranks = np.arange(1, K + 1)[None, :]
    pen = lam * np.maximum(ranks - kreg, 0)
    s_sorted = cum - Ps * U[:, None] + pen
    S = np.empty_like(s_sorted)
    np.put_along_axis(S, order, s_sorted, axis=1)
    return S


def qhat(s, alpha):
    n = len(s)
    lev = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return np.quantile(s, lev, method="higher")


def evaluate_sets(C, y, K):
    size = C.sum(1)
    cov = C[np.arange(len(y)), y]
    res = dict(coverage=cov.mean(), size=size.mean(), singleton=(size == 1).mean(),
               empty=(size == 0).mean())
    # class-conditional coverage
    cc = [cov[y == k].mean() for k in range(K) if (y == k).sum() >= 5]
    res["worst_class_cov"] = np.min(cc) if cc else np.nan
    res["ccv_gap"] = np.mean(np.abs(np.array(cc) - cov.mean())) if cc else np.nan
    # size-stratified coverage violation (Angelopoulos et al.)
    viol = []
    for s in np.unique(size):
        m = size == s
        if m.sum() >= 20:
            viol.append(abs(cov[m].mean() - res["coverage"]))
    res["sscv"] = max(viol) if viol else np.nan
    return res


def ece(P, y, bins=15):
    conf = P.max(1); pred = P.argmax(1); acc = (pred == y)
    e = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (conf > a) & (conf <= b)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return e


def methods(Pc, yc, Pt, alpha, K, rng):
    out = {}
    # LAC
    q = qhat(lac_scores(Pc, yc), alpha)
    out["LAC"] = (1 - Pt) <= q
    # class-conditional (Mondrian) LAC
    C = np.zeros_like(Pt, dtype=bool)
    sc = lac_scores(Pc, yc)
    for k in range(K):
        sk = sc[yc == k]
        qk = qhat(sk, alpha) if len(sk) > 0 else 1.0
        C[:, k] = (1 - Pt[:, k]) <= qk
    out["Mondrian-LAC"] = C
    # APS (randomised)
    Uc, Ut = rng.random(len(yc)), rng.random(Pt.shape[0])
    Sc = aps_all(Pc, Uc)[np.arange(len(yc)), yc]
    out["APS"] = aps_all(Pt, Ut) <= qhat(Sc, alpha)
    # RAPS (Angelopoulos et al. 2021), lambda=0.01, kreg=1
    Sc = aps_all(Pc, Uc, 0.01, 1)[np.arange(len(yc)), yc]
    out["RAPS"] = aps_all(Pt, Ut, 0.01, 1) <= qhat(Sc, alpha)
    # Top-k baseline calibrated on coverage (non-conformal-score naive): smallest k with cal cov>=1-a
    ranks = (-Pc).argsort(1).argsort(1)[np.arange(len(yc)), yc] + 1
    k = int(np.ceil(qhat(ranks.astype(float), alpha)))
    rt = (-Pt).argsort(1).argsort(1) + 1
    out["Top-k"] = rt <= k
    return out


def label_shift_idx(y, K, rng, conc=1.0, n=None):
    """resample test indices to Dirichlet class priors (label shift)"""
    pri = rng.dirichlet(np.ones(K) * conc)
    n = n or len(y)
    idx_by = [np.where(y == k)[0] for k in range(K)]
    counts = rng.multinomial(n, pri)
    idx = []
    for k, c in enumerate(counts):
        if len(idx_by[k]) and c:
            idx.append(rng.choice(idx_by[k], c, replace=True))
    return np.concatenate(idx)


def run(tid):
    name, X, y, catcols, numcols = load(tid)
    K = int(y.max() + 1)
    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=seed)
        Xc, Xt, yc, yt = train_test_split(Xtmp, ytmp, test_size=0.5, stratify=ytmp, random_state=seed)
        pz = prep(catcols, numcols, True).fit(Xtr)
        Ztr, Zt = np.asarray(pz.transform(Xtr), float), np.asarray(pz.transform(Xt), float)
        u = np.linalg.svd(Ztr - Ztr.mean(0), full_matrices=False)[2][0]
        proj = (Zt - Ztr.mean(0)) @ u
        far = np.abs(proj) >= np.quantile(np.abs(proj), 0.75)
        for mname, mdl in models(catcols, numcols, seed).items():
            t0 = time.time()
            try:
                mdl.fit(Xtr, ytr)
            except Exception as e:
                print(name, mname, "fit failed", e); continue
            Pc, Pt = full_proba(mdl, Xc, K), full_proba(mdl, Xt, K)
            acc = (Pt.argmax(1) == yt).mean(); e = ece(Pt, yt)
            for alpha in ALPHAS:
                for meth, C in methods(Pc, yc, Pt, alpha, K, rng).items():
                    r = evaluate_sets(C, yt, K)
                    rows.append(dict(task=tid, dataset=name, n=len(y), K=K, seed=seed, model=mname,
                                     alpha=alpha, method=meth, scenario="exchangeable",
                                     acc=acc, ece=e, fit_s=time.time() - t0, **r))
                # label shift scenario (only K>=2, alpha=0.1 and 0.05)
                if K >= 2:
                    idx = label_shift_idx(yt, K, rng, conc=1.0)
                    for meth, C in methods(Pc, yc, Pt[idx], alpha, K, rng).items():
                        r = evaluate_sets(C, yt[idx], K)
                        rows.append(dict(task=tid, dataset=name, n=len(y), K=K, seed=seed,
                                         model=mname, alpha=alpha, method=meth,
                                         scenario="label_shift", acc=(Pt[idx].argmax(1) == yt[idx]).mean(),
                                         ece=ece(Pt[idx], yt[idx]), fit_s=np.nan, **r))
            # feature-space covariate shift (model-independent): test points in the upper quartile
            # of the projection on the first principal axis of the standardised training features
            for alpha in ALPHAS:
                for meth, C in methods(Pc, yc, Pt[far], alpha, K, rng).items():
                    r = evaluate_sets(C, yt[far], K)
                    rows.append(dict(task=tid, dataset=name, n=len(y), K=K, seed=seed, model=mname,
                                     alpha=alpha, method=meth, scenario="feature_tail",
                                     acc=(Pt[far].argmax(1) == yt[far]).mean(),
                                     ece=ece(Pt[far], yt[far]), fit_s=np.nan, **r))
            # covariate shift: test points with largest Mahalanobis-like distance in model's
            # probability space are over-represented -> use the top 50% least-confident points
            conf = Pt.max(1); hard = conf <= np.median(conf)
            for alpha in ALPHAS:
                for meth, C in methods(Pc, yc, Pt[hard], alpha, K, rng).items():
                    r = evaluate_sets(C, yt[hard], K)
                    rows.append(dict(task=tid, dataset=name, n=len(y), K=K, seed=seed, model=mname,
                                     alpha=alpha, method=meth, scenario="hard_subpop",
                                     acc=(Pt[hard].argmax(1) == yt[hard]).mean(),
                                     ece=ece(Pt[hard], yt[hard]), fit_s=np.nan, **r))
    pd.DataFrame(rows).to_csv(f"results/{tid}.csv", index=False)
    return name


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    tid = int(sys.argv[1])
    t0 = time.time()
    nm = run(tid)
    print(tid, nm, f"{time.time()-t0:.0f}s", flush=True)
