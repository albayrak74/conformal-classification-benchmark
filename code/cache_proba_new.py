"""Robustness check with current tabular learners: XGBoost, LightGBM and CatBoost with library
defaults, and TabPFN v2 (Hollmann et al. 2025). On CPU, CatBoost was run on the 18 tasks with at most 2000
instances (the first 18 of tids.txt) and TabPFN on the 17 of them with at most 500 features, with the
first three partitions. Same tasks, same seeds and
the same training/calibration/test splits as cache_proba.py; probabilities are stored for post hoc
conformal evaluation. Usage: python cache_proba_new.py <task_id> <learner> ;
writes proba_new/<task_id>_<learner>.npz"""
import sys, os, time, warnings
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from run_cp import load, full_proba, prep, SEEDS
warnings.filterwarnings("ignore")
TABPFN_CKPT = os.environ.get("TABPFN_CKPT", "/tmp/tpf/w/tabpfn-v2-classifier.ckpt")


def model(name, catcols, numcols, seed, K):
    if name == "XGB":
        from xgboost import XGBClassifier
        return make_pipeline(prep(catcols, numcols, False), XGBClassifier(n_jobs=1, random_state=seed, tree_method="hist"))
    if name == "LGBM":
        from lightgbm import LGBMClassifier
        return make_pipeline(prep(catcols, numcols, False), LGBMClassifier(n_jobs=1, random_state=seed, verbose=-1))
    if name == "CAT":
        from catboost import CatBoostClassifier
        return make_pipeline(prep(catcols, numcols, False), CatBoostClassifier(thread_count=1, random_seed=seed, verbose=0))
    if name == "TABPFN":
        from tabpfn import TabPFNClassifier
        return make_pipeline(prep(catcols, numcols, False),
                             TabPFNClassifier(device="cpu", random_state=seed, model_path=TABPFN_CKPT,
                                              ignore_pretraining_limits=True, n_jobs=1))
    raise ValueError(name)


def run(tid, name):
    dname, X, y, catcols, numcols = load(tid)
    K = int(y.max() + 1); out = dict(name=dname, K=K, n=len(y), learner=name)
    seeds = SEEDS[:3] if name == "TABPFN" else SEEDS  # TabPFN on CPU: three partitions, small tasks only
    for seed in seeds:
        Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=seed)
        Xc, Xt, yc, yt = train_test_split(Xtmp, ytmp, test_size=0.5, stratify=ytmp, random_state=seed)
        out[f"s{seed}_yc"], out[f"s{seed}_yt"] = yc, yt
        mdl = model(name, catcols, numcols, seed, K); t0 = time.time()
        mdl.fit(Xtr, ytr)
        out[f"s{seed}_Pc"] = full_proba(mdl, Xc, K).astype(np.float32)
        out[f"s{seed}_Pt"] = full_proba(mdl, Xt, K).astype(np.float32)
        out[f"s{seed}_fit"] = time.time() - t0
    np.savez_compressed(f"proba_new/{tid}_{name}.npz", **out)


if __name__ == "__main__":
    try:
        import torch; torch.set_num_threads(1)
    except ImportError:
        pass
    os.makedirs("proba_new", exist_ok=True)
    tid, name = int(sys.argv[1]), sys.argv[2]; t0 = time.time()
    run(tid, name); print(tid, name, f"{time.time()-t0:.0f}s", flush=True)
