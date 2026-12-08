# conformal-classification-benchmark

Code, stored predictions and per-run results for the paper

> M. Albayrak. *Which conformal prediction set for which risk? A tabular machine learning benchmark under simulated and real distribution shift*. Manuscript submitted to *Machine Learning* (Springer).

The repository reproduces every table and figure of the paper: a benchmark of split conformal
classification on 51 OpenML-CC18 tasks with four scikit-learn learners (logistic regression,
random forest, histogram gradient boosting, multilayer perceptron), six basic and six recent set
constructions, six label-shift remedies, label-free coverage monitoring, two real-shift case studies
(ACLED explosion/remote-violence events with static and online conformal predictors, and ACS Income
across years and US states), and a robustness check with XGBoost, LightGBM, CatBoost and TabPFN.

## Contents

| Path | What it is |
|---|---|
| `code/run_cp.py` | basic benchmark for one task (LAC, Mondrian-LAC, APS, RAPS, top-k) |
| `code/run_extra.py` | Mondrian-APS, BBSE-weighted LAC, calibration-size study |
| `code/cache_proba.py` | fits the four learners once per task and seed and stores calibration/test probabilities |
| `code/extended.py`, `code/run_extended.py` | recent constructions (SAPS, RC3P, clustered CP, ERAPS, TS-APS, ST-APS) and label-shift remedies (EM, PAC-style bootstrap, robust validation, ECP) on the stored probabilities |
| `code/raps_tuned_check.py` | side check: RAPS with its penalty tuned on the same tuning part as SAPS, compared with fixed RAPS, APS and SAPS (writes `raps_tuned_check.csv.gz` and `raps_tuned_summary.csv`; the released copies are in `results/tables/`) |
| `code/pac_ci.py`, `code/run_pac_ci.py`, `code/run_acled_pac.py` | PAC label-shift prediction sets of Si et al. (2024) (Clopper–Pearson intervals, interval Gaussian elimination or exact LP bounds, rejection sampling) on the OpenML tasks and the ACLED designs |
| `code/cache_proba_new.py`, `code/run_extended_new.py`, `code/analyze_learners.py` | robustness check with XGBoost, LightGBM (51 tasks), CatBoost and TabPFN v2 (small tasks) on the same splits |
| `code/extract_acs.py`, `code/run_acs.py` | ACS Income case study (folktables definition): California 2018 → California 2021–2023 and Texas, New York, Florida, Puerto Rico 2018 |
| `code/make_tables_v3.py` | tables and numbers of the second revision |
| `code/forecast.py`, `code/forecast2.py`, `code/run_forecast2.py` | label-free coverage forecasts (ATC, BBSE, LEAP-style, COT, output-space weighting), accuracy signals (COT, MaNo, nuclear norm) and recalibration (QTC, BBSE, OSW, ECP) |
| `code/online_cp.py` | online conformal methods (ACI, quantile tracking, PID-style integrator, decaying steps, SAOCP port) |
| `code/run_acled.py`, `code/run_acled_ext.py`, `code/stream_monthly.py` | ACLED real-shift case study and online stream |
| `code/analyze*.py`, `code/table_forecast2.py`, `code/figures_ext.py` | tables, statistics and figures |
| `results/*.csv.gz` | per-run results of every experiment (basic grid, extras, tuning check, extended comparison, monitoring, ACLED case study and online stream; no raw ACLED data); `python code/unpack_results.py` restores the per-task files that the analysis scripts read |
| `results/tables/` | summary tables, statistics and the new figures of the revision |
| `proba/` | stored calibration and test probabilities, one `.npz` per OpenML task |
| `proba_new/` | stored probabilities of XGBoost, LightGBM, CatBoost and TabPFN |
| `data/acs_income.csv.gz` | ACS Income records used in the second case study (public-use microdata, extracted with `code/extract_acs.py`) |

## Reproducing

```
pip install "scikit-learn==1.9.*" openml pandas scipy matplotlib pot
cd code
for t in $(cat tids.txt); do python cache_proba.py $t; python run_extended.py $t; python run_forecast2.py $t; done
python analyze_ext.py; python table_forecast2.py; python figures_ext.py
```

To re-analyse the released results without rerunning the experiments: `cd code; python unpack_results.py; python analyze_ext.py; python table_forecast2.py; python figures_ext.py`.

Tables of the second revision: `cd code; python unpack_results.py; python table_forecast2.py; python make_tables_v3.py; python analyze_learners.py` (set `MS_OUT` to choose the output folder).

The tuned-RAPS check runs on the stored probabilities: `cd code; python unpack_results.py; python raps_tuned_check.py`.

Naming: the size-tuned temperature variant called ST-APS in the paper is stored as `ConfTS-APS` in the result files,
and the low-confidence subpopulation as `hard_subpop`.

The basic benchmark (`run_cp.py`, `run_extra.py`, `run_forecast.py`) runs from the OpenML task identifiers in
`code/tids.txt`. Set `OMP_NUM_THREADS=1` when several jobs run in parallel.

## Data

ACS Income: the American Community Survey public-use microdata are public; `code/extract_acs.py` downloads them
with folktables and writes the extracted file, which is also provided in `data/`. TabPFN v2 uses the public
classifier checkpoint `Prior-Labs/TabPFN-v2-clf` (Prior Labs License 1.1); set `TABPFN_CKPT` to its path.

OpenML-CC18 (study 99) is public; the task identifiers are in `code/tids.txt`. ACLED data
(https://acleddata.com) cannot be redistributed under its terms of use. Registered ACLED users can rebuild
the case-study file with `code/extract_acled.py` from the yearly exports (Explosions/Remote violence events,
1 January 2022 to 10 October 2025); the selection criteria are documented in the script and in the paper.

## Third-party code

`code/online_cp.py` contains a port of the SAOCP expert and meta-algorithm from
[salesforce/online_conformal](https://github.com/salesforce/online_conformal) (Apache-2.0 licence).

## Licence

Code: MIT licence. Results files: CC BY 4.0.
