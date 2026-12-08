"""Sensitivity check: default versus tuned base learners on the same splits.
Hyperparameters are tuned on the proper training set only (randomised search, 3-fold CV, log-loss),
so the calibration and test sets stay untouched and the conformal guarantee is unaffected.
Usage: python run_tune.py <task_id> ; writes tune/<task_id>.csv
"""
import sys, os, time, warnings
import numpy as np, pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from run_cp import load, models, full_proba, methods, evaluate_sets, ece, ALPHAS
from run_extra import mondrian_aps
warnings.filterwarnings("ignore")
SEEDS = [0, 1, 2]
NITER = 8
SPACE = {
    "LR": {"logisticregression__C": loguniform(1e-3, 1e2)},
    "RF": {"randomforestclassifier__max_features": ["sqrt", "log2", 0.3, 0.6],
           "randomforestclassifier__min_samples_leaf": randint(1, 11),
           "randomforestclassifier__max_depth": [None, 10, 20]},
    "HGB": {"histgradientboostingclassifier__learning_rate": loguniform(0.02, 0.3),
            "histgradientboostingclassifier__max_leaf_nodes": randint(8, 64),
            "histgradientboostingclassifier__min_samples_leaf": randint(5, 60),
            "histgradientboostingclassifier__l2_regularization": loguniform(1e-4, 10)},
    "MLP": {"mlpclassifier__alpha": loguniform(1e-6, 1e-1),
            "mlpclassifier__hidden_layer_sizes": [(64,), (128,), (128, 64), (256, 128)],
            "mlpclassifier__learning_rate_init": loguniform(1e-4, 1e-2)},
}


def run(tid):
    name, X, y, cat, num = load(tid); K = len(np.unique(y)); rows = []
    for seed in SEEDS:
        Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=seed)
        Xc, Xt, yc, yt = train_test_split(Xtmp, ytmp, test_size=0.5, stratify=ytmp, random_state=seed)
        for mname, base in models(cat, num, seed).items():
            for version in ["default", "tuned"]:
                t0 = time.time()
                if version == "default":
                    mdl = base.fit(Xtr, ytr); best = ""
                else:
                    cv = StratifiedKFold(3, shuffle=True, random_state=seed)
                    sr = RandomizedSearchCV(base, SPACE[mname], n_iter=NITER, cv=cv, scoring="neg_log_loss",
                                            random_state=seed, n_jobs=1, error_score=np.nan, refit=True)
                    sr.fit(Xtr, ytr); mdl = sr.best_estimator_; best = str(sr.best_params_)
                Pc, Pt = full_proba(mdl, Xc, K), full_proba(mdl, Xt, K)
                rng = np.random.default_rng(seed)
                meta = dict(task=tid, dataset=name, seed=seed, model=mname, version=version, K=K, n=len(y),
                            acc=(Pt.argmax(1) == yt).mean(), ece=ece(Pt, yt), fit_s=time.time() - t0, best=best)
                for alpha in ALPHAS:
                    sets = methods(Pc, yc, Pt, alpha, K, rng)
                    sets["Mondrian-APS"] = mondrian_aps(Pc, yc, Pt, alpha, K, rng.random(len(yc)), rng.random(len(yt)))
                    for meth, C in sets.items():
                        rows.append(dict(**meta, alpha=alpha, method=meth, **evaluate_sets(C, yt, K)))
    os.makedirs("tune", exist_ok=True)
    pd.DataFrame(rows).to_csv(f"tune/{tid}.csv", index=False)
    print(tid, name, flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]))
