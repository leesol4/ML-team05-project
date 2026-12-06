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

All tables and figures are computed by the code from the run's own outputs; none are typed in by hand. `src/make_figures.py` draws six figures into `results/figures/`: per-view accuracy and confident mistakes, CV accuracy of each combination rule, each CV fold and Validation, per-view Binary AUC, the Test comparison, and accuracy versus the number of boosting rounds (200, 400 and 650). Only the Test comparison uses Test; the others use CV and Validation, the data used to choose the method.

For Open96, TPR(site) is the share of monitored traces that are detected **and** assigned to the correct site. The threshold is set on Validation unmonitored traffic to reach the target FPR and is then applied unchanged to Test.

## 5. Reproduce

This section is a complete walkthrough. You do not need any other document. Commands are for a terminal on macOS or Linux; on Windows, use WSL (Ubuntu) and follow the Linux instructions.

### 5.0 Choose a path

| Path | What it does | Time | What you need |
|---|---|---|---|
| **A. Quick evaluation** (5.3) | Recomputes every table and curve from the trained probabilities | 5–10 minutes | This repository, `probabilities_bundle.zip` |
| **B. Full retraining** (5.4) | Retrains all 100 models from the raw traces, then does everything in A | under 1 hour on a 128-core server; 8–10 hours on a 14-core laptop | This repository, the two raw trace files |

Both paths need the setup in 5.1 and 5.2. The progress messages the code prints are in Korean; the words to look for are listed in 5.6.

### 5.1 Get the code

```bash
git clone https://github.com/leesol4/ML-team05-project.git
cd ML-team05-project/main_project
```

Run every command in this section from inside `main_project/`. The three data files that the code needs for path A (`split_manifest.csv`, `trace_metadata.csv`, `feature_matrix.npz`) are already in `data/`.

### 5.2 Create the Python environment (once)

**Step 1. Check your Python version.**

```bash
python3 --version
```

You need **Python 3.9, 3.10, 3.11 or 3.12**. The pinned numpy and scipy versions cannot be installed on 3.13 or later.

**Step 2. If your version is 3.13 or later (or Python is missing),** install Python 3.11 with [uv](https://docs.astral.sh/uv/). It installs into your home folder and does not need administrator rights or change your system Python.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.local/bin/env           # or open a new terminal
uv python install 3.11
uv python find 3.11               # prints the path of the new Python
```

**Step 3. (macOS only) Install OpenMP,** which LightGBM needs. This requires [Homebrew](https://brew.sh).

```bash
brew install libomp
```

**Step 4. Create the environment.** This makes `main_project/.venv` with the exact package versions we used.

```bash
bash server/setup_env.sh                              # if python3 is 3.9–3.12
bash server/setup_env.sh "$(uv python find 3.11)"     # if you installed 3.11 with uv in Step 2
```

**Step 5. Check it.** The last line of Step 4 should be:

```
ok 4.6.0 1.6.1 2.0.2 2.3.3
```

These are the versions of LightGBM, scikit-learn, numpy and pandas. If you see an error instead, see 5.6. Everything below uses this environment automatically; you do not need to activate it.

### 5.3 Path A: quick evaluation (for grading)

**Step 1. Get the bundle.** The probability bundle (`probabilities_bundle.zip`, 114 MB) holds the per-view probabilities from our retraining run on the lab server (5.5). It is too large for the repository: [open an issue](https://github.com/leesol4/ML-team05-project/issues) in this repository and we will reply with a download link.

**Step 2. Put it in `main_project/` and check that the download is complete.**

```bash
shasum -a 256 probabilities_bundle.zip      # Linux: sha256sum probabilities_bundle.zip
```

The output must start with `b130ea2d5f0efa267f78fb87e0f0afd9c067922f083b39557f1eed6f862d632a`.

**Step 3. Run the evaluation.**

```bash
bash run.sh --bundle probabilities_bundle.zip
```

This unpacks the bundle and checks the SHA-256 of all 100 files, checks the splits, runs every analysis, draws the curves and compares the results with the reported values.

**Step 4. Check the result.**

- The last line of the output is `ALL DONE`.
- Open `results/compare_Q10_test_v2.csv`. Each row lists a metric, the reported value (`reported_1129`) and the value just computed (`retrained`). With the bundle, the `diff_pp` column should show the same values as in the retraining check in 5.5 (all within 0.14 percentage points).
- Other outputs: the per-analysis tables `results/Q*.csv`, `results/Q03_meta_learner.json` the ROC and PR curves in `results/curves/*.png` and the six report figures in `results/figures/*.png` (section 4). A log of the run is in `results/logs/`.

### 5.4 Path B: full retraining

**Step 1. Add the raw traces.** They come from the course dataset (the Google Drive folder `Machine Learning Dataset`) and are not in this repository. Copy these two files into `main_project/data/`:

| File | Size | SHA-256 |
|---|---|---|
| `mon_standard.pkl` | 716,586,183 bytes | `bc7dd99fe3e13cdedb504251a3b43be52776ee51cda2ea91ba7dc1e80d4fd18e` |
| `unmon_standard10.pkl` | 428,241,769 bytes | `e763814fe22dfa6264b5106fe1b7d43b68df694767cd09623edbe300505671ce` |

The folder also contains `unmon_standard10_3000.pkl` and a notebook; you do not need them. Check the copies:

```bash
shasum -a 256 data/*.pkl        # Linux: sha256sum data/*.pkl
```

To keep the data somewhere else, set `WF_DATA` in Step 2 instead. `data/README.md` describes every data file.

**Step 2. Set the thread counts.** Copy the example settings file and edit it if needed.

```bash
cp server/env.sh.example server/env.sh
```

`server/env.sh` has these settings:

| Setting | Meaning | Our value |
|---|---|---|
| `WF_DATA` | folder with the data files. Commented out = `main_project/data` | default |
| `WF_CACHE`, `WF_RESULTS` | where features (about 1.1 GB) and results are written. Commented out = `main_project/cache`, `main_project/results` | default |
| `NJOBS` | CPU threads used by **one** model. **This can change the results**, so pick it once and never change it during a run | 16 |
| `WF_PARALLEL` | how many models train at the same time. Does **not** change the results | 4 on our 128-core server |

Keep `NJOBS × WF_PARALLEL` at or below your number of CPU cores (`nproc` on Linux, `sysctl -n hw.ncpu` on macOS). On a laptop, use `NJOBS` = number of cores (at most 16) and `WF_PARALLEL=1`. Without a `server/env.sh`, the code uses the default folders inside `main_project/`, `NJOBS` = cores (at most 16) and one model at a time.

**Step 3. Dry run.** This checks the data path and prints every command without running anything.

```bash
bash run.sh --dry-run
```

It should end with `ALL DONE` and list 100 training jobs. If it stops with "raw trace가 없습니다" (raw traces not found) or "입력 데이터가 없습니다" (input data not found), Step 1 or `WF_DATA` is wrong.

**Step 4. Start the run inside tmux.** The run takes from under an hour to several hours. On a remote server, run it inside `tmux` so that it keeps going if your connection drops. Start it **once**: two runs at the same time compete for the same files.

```bash
tmux new -s wf          # skip on a laptop you keep open
bash run.sh
```

To leave the run in the background, press `Ctrl+b`, then `d`. To return to it: `tmux attach -t wf`. Do not type into the window where the run is going; `Ctrl+c` there stops it.

**Step 5. Watch the progress** from a second terminal:

```bash
ps -eo args | grep -c "[r]eproduce.py"       # 1 = running (0 = finished or stopped; 2 or more = started twice, see 5.6)
grep "완료\|실패" $(ls -t results/logs/run_*.log | head -1) | tail -n 5
```

The second command shows the latest finished jobs, for example `train 37/100 완료 P04_S0_open96_full 151s (경과 24분)` (job 37 of 100 finished in 151 s, 24 minutes since training started). The run goes through these stages:

1. `check`: split checks, a few seconds. Ends with `ALL OK`.
2. `setup`: raw trace cache and features for all views, a few minutes. A message that `clean_features.npz` is missing is expected (see 5.5).
3. `train`: 100 models. Each job's log is in `results/logs/jobs_<time>/`.
4. `eval`: analyses, curves and the comparison, about 10 minutes.

**Step 6. Check the result.** The run is finished when the last line of the log is `ALL DONE`:

```bash
tail -n 3 $(ls -t results/logs/run_*.log | head -1)
```

Then read `results/compare_Q10_test_v2.csv` as in 5.3 Step 4. Differences of a few tenths of a percentage point are normal when retraining (5.5).

**Step 7 (optional). Make your own bundle.** This packs the trained probabilities so that path A can be run on another computer:

```bash
bash run.sh --stage bundle      # writes results/probabilities_bundle.zip
```

**Stopping and resuming.** If the run stops for any reason, run the same command (`bash run.sh`) again. Finished jobs are skipped, and files are written under a temporary name and renamed at the end, so no half-written file is used. To start over from scratch, run `bash run.sh --fresh`; it moves the old results to `results/_backup_<time>/` and does not delete them.

**Other options.** `bash run.sh --scope test` trains only the 70 models that the Test tables and curves need (it skips cross-validation). `bash run.sh --stage eval` reruns only the analyses. On a Slurm cluster, use `sbatch server/slurm_job.sh`.

### 5.5 Reproducibility

- Each model is an independent job with a fixed seed and fixed settings, so `WF_PARALLEL` (how many jobs run at once) does not affect the results.
- `NJOBS`, the number of LightGBM threads per model, can. It is recorded in `results/run_info.json`, and resuming with a different `NJOBS` stops the run.
- LightGBM `extra_trees` can build slightly different trees on different CPUs and thread counts, and `n01_team_features.py` recomputes the 347 base features because the team notebook's `clean_features.npz` is not included. Retraining can therefore move a few predictions. The same machine with the same `NJOBS` gives the same values, and the bundle in 5.3 gives the same values on any machine. The evidence for the improvement is the 1122 vs 1129 difference on the same probabilities.
- **Retraining check.** We retrained all 100 models from the raw traces on a 128-core Linux server (Python 3.11, `NJOBS=16`, `WF_PARALLEL=4`, under an hour) and compared every value in `reference/` (`results/compare_Q10_test_v2.csv`). S1 Open96 and S1 Binary matched exactly. The largest difference elsewhere was 0.14 pp (a few traces). S1 Closed95 Test accuracy was 70.03% (reported 70.11%) for 1129 and 68.61% (68.63%) for 1122, so the improvement holds (+1.42 pp; +1.53 pp when trained on Train+Validation).

### 5.6 Troubleshooting

| Problem | Cause and fix |
|---|---|
| `setup_env.sh` says Python 3.9–3.12 is needed, or pip fails while building numpy | Your Python is 3.13 or later. Follow 5.2 Step 2, delete the old environment with `rm -rf .venv`, and run Step 4 again with `"$(uv python find 3.11)"`. |
| `No module named 'numpy'` (or another package) | The environment was not created completely. Run `rm -rf .venv` and 5.2 Step 4 again. |
| macOS: `Library not loaded: libomp.dylib` | Run `brew install libomp` (5.2 Step 3). |
| `raw trace가 없습니다` (raw traces not found) | Full retraining needs the two PKL files. Check 5.4 Step 1 and, if you set it, the `WF_DATA` line in `server/env.sh`. For path A you do not need them: use `bash run.sh --bundle …`. |
| `입력 데이터가 없습니다` (input data not found) | One of the three files in `data/` is missing. Restore them with `git checkout -- data/`. |
| `확률 파일은 NJOBS=…로 학습됐습니다` (trained with a different NJOBS) | You changed `NJOBS` in the middle of a run. Set it back, or start over with `bash run.sh --fresh`. |
| `results/에 번들과 다른 확률 파일` (results/ already has different probability files) | You trained before and are now unpacking a bundle. Run `bash run.sh --fresh --bundle probabilities_bundle.zip`. |
| `해시 불일치` (hash mismatch) | The bundle download is incomplete or damaged. Download it again and check 5.3 Step 2. |
| `ps` shows 2 or more `reproduce.py` | The run was started twice. Stop all of them with `pkill -u $USER -f reproduce.py`, wait until `ps -eo args \| grep -c "[r]eproduce.py"` prints 0, then start once with `bash run.sh --fresh`. |
| A job fails (`실패`, failed) | The run stops and prints the end of the failed job's log (in `results/logs/jobs_<time>/`). After fixing the cause, run `bash run.sh` again; finished jobs are skipped. |
| `tail: unexpected argument '-3'` | Some Linux systems need `tail -n 3` instead of `tail -3`. |

Korean words in the output: `완료` = finished, `실패` = failed, `경과` = elapsed, `분` = minutes, `중단됨` = stopped.

## 6. Repository layout

```
main_project/
├── README.md                this document
├── run.sh, reproduce.py     entry point and stage driver
├── requirements.txt         pinned versions
├── configs/                 frozen configurations: 1122 (arithmetic mean) and 1129 (geometric mean), written before Test
├── reference/               reported 1129 results (Q06–Q10, results_summary.md) used for comparison
├── data/                    derived data (split, metadata, B3 features, data team's baseline results) and data/README.md; raw traces are not included
├── src/
│   ├── common.py, c00*, c01, n01, n02    data loading and checks, raw trace cache, 347 features, LightGBM settings
│   ├── p01_s1_views.py                    view features and per-view S1 Closed95 training (CV, Validation, Test)
│   ├── p04_multiview_transfer.py          the same 10 views for Open96, Binary and S0
│   ├── q00_split_check.py                 split checks
│   ├── q03_meta_learner.py                LR meta-learner (comparison only, rejected)
│   ├── q04, q06–q10                       combination rules, Open96 and Binary analyses, Test evaluation
│   ├── q11_rules_ablation.py              view ablation, combination rules and floor values
│   ├── q12_curves.py                      ROC and PR curves
│   └── make_figures.py                    six report figures computed from the run's outputs → results/figures/
├── model_candidates/        preliminary model comparison on B3 features (RF, k-NN, MLP, CatBoost, LightGBM); see its README
├── docs/                    analysis notes (Korean), 1122 reproduction check, figures from the original write-up
├── server/                  setup_env.sh (Python environment), env.sh.example (paths and threads), slurm_job.sh
└── results/                 retraining outputs and logs (created by a run, not in the repository)
```

## 7. Limitations

- Test is a split the 1122 work had already looked at several times. The 1129 rule was fixed before looking at Test, but this is not a fully independent check.
- The +1.48 pp on S1 Closed95 is 56 of 3,800 Test traces. The support is that all three CV folds, Validation and both Test runs (trained on Train, and on Train+Validation) move in the same direction.
