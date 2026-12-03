# Multi-view LightGBM Ensemble with a Geometric-Mean Combination Rule

This project is a website fingerprinting attack on Tor traffic. It trains the same LightGBM classifier on 10 different views of each traffic trace and combines the views' class probabilities. The final version (1129) changes only the combination rule of the earlier ensemble (1122), from the **arithmetic mean to the geometric mean**. It trains no additional models and adds no model complexity.

## 1. Results

Test results. 1122 and 1129 use the same trained models and differ only in how they combine the probabilities.

| Task | Metric | 1122 (arithmetic mean) | 1129 (geometric mean) | Change |
|---|---|---|---|---|
| S1 Closed95 | Accuracy | 68.63% | **70.11%** | +1.48 pp |
| S1 Closed95 | Macro-F1 | 65.76% | 67.45% | +1.69 pp |
| S1 Closed95 (retrained on Train+Validation) | Accuracy | 69.39% | **70.84%** | +1.45 pp |
| S0 Closed95 | Accuracy | 94.70% | 94.74% | +0.04 pp |
| S1 Open96 (threshold at 3% Validation FPR) | TPR(site) / FPR / Precision | 57.13% / 2.60% / 90.42% | 57.74% / 2.60% / 91.38% | +0.61 pp / same / +0.96 pp |
| S0 Open96 (threshold at 2% Validation FPR) | TPR(site) / FPR / Precision | 87.12% / 1.60% / 98.22% | 87.12% / 1.60% / 98.22% | same |
| S1 Binary (threshold 0.5) | TPR / FPR / Precision / AUC | 93.24% / 24.70% / 87.76% / 0.9373 | 93.16% / 24.20% / 87.97% / 0.9407 | −0.08 pp / −0.50 pp / +0.21 pp / +0.0034 |

- We chose the combination rule with 3-fold cross-validation (CV) inside Train and with Validation, froze it in `configs/`, and then evaluated Test once.
- Evidence for the choice: CV accuracy rose from 64.33% to 65.41% and improved in all three folds. Validation accuracy rose from 71.37% to 71.66%.
- The changes on the S0 tasks and on Binary amount to a handful of samples, so we read them as unchanged.
- The full tables, with four Open96 operating points and the Validation scores, are in `reference/results_summary.md`.
- Comparison with prior work: the closed-world accuracies in the course material (CUMUL 97.3%, k-FP 95.5%, k-NN 95.0%) train and test on repeated visits to the same pages. S0 Closed95 matches that setting and reaches 94.74%. S1 tests on URLs never seen in training, which is harder, so we do not compare it with those numbers. The datasets differ, so treat this as a reference point.

## 2. Method

- **Cleaning.** Before feature extraction, every trace is cleaned to remove capture artifacts: keep packets up to 55.5 s of the original capture, drop the first 50 packets, reset the first remaining timestamp to zero, and keep packets through 50 s. All views are cut from the cleaned trace (`clean()` in `src/n01_team_features.py`).
- **Views.** The 10 views are the full trace (full), the trace without size features (nosize), the first 300, 1,000 and 3,000 packets, the last 100, 300, 1,000 and 3,000 packets, and packets 1,000 to 3,000. Each view feeds 347 features to LightGBM with 650 rounds, learning rate 0.05, 31 leaves and `extra_trees`.
- **Diagnosis.** In 56–74% of their wrong predictions, the views still gave one class a probability of 0.5 or more (38% for the middle-segment view). When the arithmetic mean was wrong, a single view produced 38% of the winning score on its own.
- **Fix.** Use the geometric mean, `argmax_c mean_v log(p_v(c) + 1e-6)`. A class scores high only when several views agree on it.
- **Open96.** The detection score that decides whether a trace is monitored stays as in 1122: the maximum site probability of the arithmetic mean. Only the choice of site uses the geometric mean.
- **Binary.** The score is the normalized geometric mean of the monitored probabilities, with a threshold of 0.5.
- The evidence and the rejected alternatives (an LR meta-learner, adding or removing views, threshold tuning) are in `docs/` (in Korean).

## 3. Data and splits

The data are 29,000 Tor traces: 19,000 monitored traces (95 sites) and 10,000 unmonitored traces. `src/q00_split_check.py` checks the splits, and every check passes.

**What is in the repository.** The raw traces from the course dataset are not included. The three files our team derived from them are included in `data/`, because the results cannot be reproduced without them:

| File | Contents | In the repository |
|---|---|---|
| `split_manifest.csv` | Train / Validation / Test assignment for S0 and S1 (seed 20261022). No code in this repository can regenerate it | Yes |
| `trace_metadata.csv` | trace_id, monitored or unmonitored, URL, visit index and labels for each trace | Yes |
| `feature_matrix.npz` | 20 B3 summary features per trace, used for the split checks and the baseline | Yes |
| `mon_standard.pkl`, `unmon_standard10.pkl` | Raw traces from the course dataset (about 1.1 GB), needed only for full retraining | No — see `data/README.md` |

| Protocol | Train (monitored / unmonitored) | Validation | Test | Split unit |
|---|---|---|---|---|
| S0 | 13,300 / 7,000 | 2,850 / 1,500 | 2,850 / 1,500 | Repeated visits to the same URL are divided across splits |
| S1 | 11,400 / 6,000 | 3,800 / 2,000 | 3,800 / 2,000 | Whole URLs. No URL appears in two splits, so Test uses unseen URLs |

- No trace appears in two splits, and each split contains all 95 sites in equal numbers.
- CV folds share no URLs, and training and CV never use Validation or Test rows.
- The code that opens Test stops unless the frozen configuration exists.

## 4. Metrics

| Task | Metric | File |
|---|---|---|
| Closed world (Closed95, no unmonitored samples) | Accuracy (and Macro-F1) | `Q10_test_v2.csv`, `Q06_geo_eval.csv` |
| Open world (Open96, Binary) | TPR, FPR, Precision | `Q10_test_v2.csv`, `Q07_open96_hybrid.csv`, `Q09_binary_views.csv` |
| Open world (Open96, Binary) | ROC curve and AUC, precision-recall curve and AP | `src/q12_curves.py` → `Q12_curves.csv`, `curves/*.png` |

For Open96, TPR(site) is the share of monitored traces that are detected **and** assigned to the correct site. The threshold is set on Validation unmonitored traffic to reach the target FPR and is then applied unchanged to Test.

## 5. Reproduce

### 5.1 Setup

The derived data files are in `data/`. For full retraining, also add the raw traces as described in `data/README.md`. The code runs on macOS and Linux with Python 3.9–3.12 (use WSL on Windows). Python 3.11 or 3.12 lets one environment run both this project and `extra_credit/`. On macOS, LightGBM needs `brew install libomp`.

```bash
bash server/setup_env.sh      # pinned environment in <repo>/.venv (lightgbm 4.6.0, scikit-learn 1.6.1, numpy 2.0.2, pandas 2.3.3)
```

### 5.2 Quick evaluation (for grading, a few minutes)

The probability bundle (`probabilities_bundle.zip`) holds the per-view probabilities trained on the lab server. With it, every table and curve is recomputed without training. The data it needs are already in `data/`, so the repository and the bundle are all you need.

```bash
bash run.sh --bundle probabilities_bundle.zip   # verify hashes → check splits → analyses and curves → compare with reported values
```

- The bundle records the SHA-256 of every file and the training environment (host, `NJOBS`, package versions). The hashes are checked on extraction.
- Outputs: `results/compare_Q10_test_v2.csv` (reported and recomputed values side by side), `results/Q*.csv`, `results/Q03_meta_learner.json` and `results/curves/*.png`.

### 5.3 Full retraining

```bash
cp server/env.sh.example server/env.sh   # set the data path (WF_DATA), NJOBS and WF_PARALLEL
bash run.sh --dry-run                    # print the commands and check the data path
bash run.sh                              # check splits → features → retrain 100 models → analyses and curves → compare
bash run.sh --scope test                 # only what the Test tables and curves need (skips CV, 70 models)
bash run.sh --stage bundle               # pack the trained probabilities into results/probabilities_bundle.zip (for 5.2)
```

- **Parallel runs.** `--parallel N` (or `WF_PARALLEL`) runs N jobs at once. On a 128-core server use `NJOBS=16` and `--parallel 8`. Each job writes its log to `results/logs/jobs_*/`.
- **Run time.** Sequentially, about 8–10 hours on 14 cores. Parallel runs shorten the training stage accordingly, and the nine single-core feature jobs also run in parallel.
- **Resuming.** Rerun the same command and finished jobs are skipped. Files are written under a temporary name and then renamed, so no half-written file is left behind.
- Slurm users can submit `sbatch server/slurm_job.sh`.

### 5.4 Reproducibility

- Each model is an independent job with a fixed seed and fixed settings, so `--parallel` (how many jobs run at once) does not affect the results.
- What does affect the results is `NJOBS`, the number of LightGBM threads per model. It is recorded in `results/run_info.json`, and resuming with a different `NJOBS` stops the run (use `--fresh` to back up the old results and start over). If unset, it defaults to the smaller of the core count and 16.
- LightGBM `extra_trees` builds slightly different trees on different CPUs and thread counts, so retraining on another machine can move Test accuracy by about 0.5 pp. The same machine with the same `NJOBS` gives the same values, and the bundle in 5.2 gives the same values on any machine. The evidence for the improvement is the 1122 vs 1129 difference on the same probabilities.

## 6. Repository layout

```
main_project/
├── README.md                this document
├── run.sh, reproduce.py     entry point and stage driver
├── requirements.txt         pinned versions
├── configs/                 frozen configurations: 1122 (arithmetic mean) and 1129 (geometric mean), written before Test
├── reference/               reported 1129 results (Q06–Q10, results_summary.md) used for comparison
├── data/                    derived data (split, metadata, B3 features) and data/README.md; raw traces are not included
├── src/
│   ├── common.py, c00*, c01, n01, n02    data loading and checks, raw trace cache, 347 features, LightGBM settings
│   ├── p01_s1_views.py                    view features and per-view S1 Closed95 training (CV, Validation, Test)
│   ├── p04_multiview_transfer.py          the same 10 views for Open96, Binary and S0
│   ├── q00_split_check.py                 split checks
│   ├── q03_meta_learner.py                LR meta-learner (comparison only, rejected)
│   ├── q04, q06–q10                       combination rules, Open96 and Binary analyses, Test evaluation
│   ├── q11_rules_ablation.py              view ablation, combination rules and floor values
│   ├── q12_curves.py                      ROC and PR curves
│   └── make_figures.py                    report figures drawn from the reported numbers (curves from a run are in results/curves/)
├── docs/                    analysis notes (Korean), 1122 reproduction check, 5 figures
├── server/                  environment setup, path example, Slurm job script
└── results/                 retraining outputs and logs (created by a run, not in the repository)
```

## 7. Limitations

- Test is a split the 1122 work had already looked at several times. The 1129 rule was fixed before looking at Test, but this is not a fully independent check.
- The +1.48 pp on S1 Closed95 is 56 of 3,800 Test traces. The support is that all three CV folds, Validation and both Test runs (trained on Train, and on Train+Validation) move in the same direction.
