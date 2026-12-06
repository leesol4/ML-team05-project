# Model candidates: preliminary comparison on B3 features

Before the main project settled on LightGBM, we compared candidate models on the 20 B3 summary features with the same S0 and S1 splits as the main project. This folder holds that comparison: the code, the Colab notebooks it was first run in, and the recorded results.

It is the source of the "Initial benchmark" chart on slide 4 of the final presentation, and of the "Raw Baseline" columns on slides 11 and 12. Section 3 reproduces every number in section 1 from the files in this repository; no download is needed.

Two later experiments are also here, each with its own section: the final 330-feature Random Forest from a teammate (`rf_final_330d/`, section 6) and an RBF-SVM tuning of 90 configurations (`run_svm_tuning.py`, section 7).

## 1. Results

Closed95 Test accuracy (slide 4, "Initial benchmark"):

| Model | S0 | S1 | Source |
|---|---:|---:|---|
| RBF-SVM | 56.04% | 39.45% | `../data/experiment_results.csv` (data team's baseline run, `C=10`, `gamma=scale`) |
| RF | 71.54% | 41.74% | `reference/rf_knn/test_results.csv` |
| MLP | 55.54% | 37.37% | `reference/lightgbm_mlp_catboost/test_results.csv` |
| CatBoost | 60.42% | 39.97% | same |
| LightGBM | 70.32% | 41.58% | same |
| k-NN | 55.89% | 35.03% | `reference/rf_knn/test_results.csv` (not on the slide) |

S1 LightGBM on B3 is also the "Raw Baseline (20D)" on later slides:

| Slide | Task | Metric | Value | File |
|---|---|---|---:|---|
| 11 | Closed95 | Accuracy | 41.58% | `reference/lightgbm_mlp_catboost/test_results.csv` |
| 11 | Binary | TPR / FPR / Precision / F1 | 87.63% / 37.60% / 81.58% / 84.50% | same |
| 12 | Open96 | Site TPR / FPR | 31.32% / 9.50% | same |

In the result files, TPR is `test_recall` and site TPR is `test_site_identification`. Open96 here takes the most probable of the 96 classes; it does not use the Validation-set threshold of the main project. Slide 12 marks this as "original evaluation".

## 2. Method

**Data.** All 29,000 traces (19,000 monitored from 95 sites, 10,000 unmonitored), each described by the 20 B3 features in `../data/feature_matrix.npz`. Splits come from `../data/split_manifest.csv`: S0 divides visits within each URL (70/15/15), S1 divides whole URLs (60/20/20), so S1 Test contains only URLs never seen in training.

**Tasks.** Closed95 (95 monitored sites), Binary (monitored or not) and Open96 (95 sites plus one class for unmonitored traffic), each on S0 and S1.

**Selection rules, the same in both scripts:**

1. Train each candidate on Train only and score it on Validation.
2. For each model, task and protocol, keep the candidate with the best Validation score (Closed95 and Open96: Macro-F1; Binary: F1). Write all choices to `frozen_selection.json` before any Test prediction.
3. Retrain the chosen candidate on Train and score it once on Test. Train and Validation are never merged.

**Candidates** (full grids at the top of each script):

| Script | Model | Candidates |
|---|---|---|
| `run_rf_knn.py` | RF | 120 trees, `max_features=sqrt`; `min_samples_leaf` 1 or 3; `max_depth` none or 20 (3 candidates) |
| | k-NN | `k` = 3, 7, 15 with distance weights, and `k` = 7 with uniform weights; features standardized on Train |
| `run_lightgbm_mlp_catboost.py` | LightGBM | 100–180 rounds, learning rate 0.05–0.1, 15 or 31 leaves (3 candidates) |
| | MLP | hidden layers (64), (64, 32) or (128, 64); features standardized on Train |
| | CatBoost | 200–300 iterations, depth 4, 6 or 8 |

All models use seed 20261022 and 3 CPU threads.

## 3. Reproduce

This section is a complete walkthrough. Commands are for a terminal on macOS or Linux; on Windows, use WSL (Ubuntu) and follow the Linux instructions. Google Colab is covered in 3.7.

### 3.0 What you need

| Item | Details |
|---|---|
| Computer | macOS or Linux, about 2 GB of free disk space for the Python packages. Only the CPU is used, so a laptop works |
| Time | RF and k-NN: about 6 minutes. LightGBM, MLP and CatBoost: about 3 hours for the Validation phase and 2 hours for the Test phase. These are the recorded times on a Google Colab CPU; each model uses 3 threads, so more cores do not make it faster |
| Data | Nothing to download. The four input files are in `main_project/data/` |
| Python | 3.12 or later; 3.13 matches the recorded runs |

### 3.1 Get the code

```bash
git clone https://github.com/leesol4/ML-team05-project.git
cd ML-team05-project/main_project/model_candidates
```

Run every command in this section from inside `main_project/model_candidates/`.

### 3.2 Create the Python environment (once)

**Step 1. Check your Python version.**

```bash
python3 --version
```

If it is older than 3.12, or if Step 3 fails, install Python 3.13 with [uv](https://docs.astral.sh/uv/). It installs into your home folder and does not change your system Python.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.local/bin/env           # or open a new terminal
uv python install 3.13
```

**Step 2. Create the environment** in `model_candidates/.venv`. Use the line that matches Step 1.

```bash
python3 -m venv .venv                          # with your own Python
"$(uv python find 3.13)" -m venv .venv         # with Python 3.13 from uv
```

**Step 3. Install the packages** at the versions of the recorded runs:

```bash
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

If this fails (for example, no prebuilt package for your Python version), install the latest versions instead. Results can then differ slightly from the reference (3.6).

```bash
.venv/bin/python -m pip install numpy pandas scikit-learn lightgbm catboost threadpoolctl
```

**Step 4. (macOS only)** If LightGBM later reports that it cannot find OpenMP (`libomp`), run `brew install libomp` ([Homebrew](https://brew.sh)).

**Step 5. Check it.** This should print four version numbers without an error:

```bash
.venv/bin/python -c "import sklearn, lightgbm, catboost, pandas; print(sklearn.__version__, lightgbm.__version__, catboost.__version__, pandas.__version__)"
```

### 3.3 Check the input data

```bash
shasum -a 256 ../data/feature_matrix.npz ../data/trace_metadata.csv ../data/split_manifest.csv ../data/experiment_results.csv
```

On Linux, use `sha256sum` instead of `shasum -a 256`. The output must be:

```
8d60291d772d47704c85f6155da355b7b90d134e4b7804e9f215ae90d8e09459  ../data/feature_matrix.npz
8f9f0c21855482a0b81b908346926142ef8ed914d7f9302466de0b099c1ca184  ../data/trace_metadata.csv
69a4380ffaa75197c1a211b52eaa08c80fc65f64ec0df8dd42e81dcf9b8a7891  ../data/split_manifest.csv
8ac8abadcb5f6db5195caa83c2d7eaacb0e067d4b6d5d23fc7681f1875517da9  ../data/experiment_results.csv
```

These are the files the recorded results were computed from. Both scripts also check the data before training and stop with an `AssertionError` if something is wrong.

### 3.4 RF and k-NN (about 6 minutes)

```bash
.venv/bin/python run_rf_knn.py --evaluate-test
```

It first scores all candidates on Validation, prints `FROZEN ALL VALIDATION SELECTIONS 12`, then evaluates the 12 chosen models on Test, prints comparison tables with the data team's baselines, and ends with `DONE <output folder>`. The results are in `main_project/results/model_candidates/rf_knn/`.

To run fewer tasks, add for example `--tasks closed95`. Without `--evaluate-test`, it stops after the Validation phase.

### 3.5 LightGBM, MLP and CatBoost (about 5 hours)

Run the two phases in order. The Test phase reads the choices that the Validation phase froze, and refuses to run if the input data changed in between.

```bash
.venv/bin/python run_lightgbm_mlp_catboost.py --phase validation    # 54 candidates, ends with "FROZEN 18 candidates 54"
.venv/bin/python run_lightgbm_mlp_catboost.py --phase test          # 18 chosen models, ends with "DONE 18 Test rows"
```

Because this takes hours, you can run it in the background and log the output:

```bash
nohup sh -c '.venv/bin/python -u run_lightgbm_mlp_catboost.py --phase validation && .venv/bin/python -u run_lightgbm_mlp_catboost.py --phase test' > three_models.log 2>&1 &
tail -f three_models.log          # Ctrl+C stops watching, not the run
```

On a laptop, keep it plugged in and stop it from sleeping (macOS: run `caffeinate -i` in another terminal). If the run stops, start it again from the phase that did not finish; each phase starts over from the beginning.

Warnings such as `X does not have valid feature names` are expected and harmless.

### 3.6 Compare with the recorded results

```bash
python3 compare_with_reference.py
```

This compares each new `test_results.csv` with the one in `reference/` and prints one line per protocol, task and model:

```
== rf_knn
  OK  S0 closed95 RF                   accuracy  71.54% (reference  71.54%)  largest difference 0.00 pp (test_accuracy)
  ...
largest difference: 0.00 pp (tolerance 0.5 pp)
```

`OK` means every Test metric is within 0.5 percentage points of the recorded value; `DIFF` means at least one is not. It also checks `svm_tuning/` (section 7). Scripts you did not run are reported as skipped. The script needs only Python, not the environment.

What to expect:

- The recorded runs used Linux (Google Colab), Python 3.13 and the versions in `requirements.txt`. With the same versions, RF and k-NN should give the same values.
- On another CPU, operating system or package version, LightGBM, CatBoost and especially MLP can move by a few traces. `python3 compare_with_reference.py --tol 1` allows 1 percentage point.

### 3.7 Alternative: Google Colab

The notebooks in `notebooks/` are the ones the results came from. Each one installs its packages, asks you to upload the input data, writes the script, and runs it.

1. Make the upload file. From `main_project/model_candidates/`:
   ```bash
   cd ../data && zip ../Model_Team_Data.zip feature_matrix.npz trace_metadata.csv split_manifest.csv experiment_results.csv && cd -
   ```
   This creates `main_project/Model_Team_Data.zip`.
2. Open [Google Colab](https://colab.research.google.com), choose **File → Upload notebook**, and select `notebooks/rf_knn_colab.ipynb` or `notebooks/lightgbm_mlp_catboost_colab.ipynb`. Keep the default CPU runtime.
3. Choose **Runtime → Run all** and upload `Model_Team_Data.zip` when asked.
4. The last cell downloads the results as a ZIP. To compare them, unzip it into `main_project/results/model_candidates/rf_knn/` or `.../lightgbm_mlp_catboost/` and run 3.6.

The `rf_knn_colab.ipynb` notebook does not install packages itself; it uses the versions that Colab provides.

### 3.8 Troubleshooting

| Problem | What to do |
|---|---|
| `pip install -r requirements.txt` fails while building NumPy (`Python dependency not found`), e.g. on Python 3.14 | The pinned versions have no prebuilt package for your Python. Install the latest versions instead (3.2 Step 3, second command) |
| `ModuleNotFoundError` | Use `.venv/bin/python`, not `python3`, or repeat 3.2 Step 3 |
| `AssertionError` on startup | The input data is missing or differs from the recorded data. Repeat 3.3 |
| `AssertionError: 입력 파일 누락` ("input file missing"), or `run_rf_knn.py` fails at the very end with `FileNotFoundError: ... experiment_results.csv` | Your copy of the repository is missing `main_project/data/experiment_results.csv`. Pull the latest version and run again |
| LightGBM cannot load `libomp` (macOS) | `brew install libomp` |
| The Test phase stops with `데이터 해시가 달라짐` ("data hash changed") | The input data changed after the Validation phase. Restore the files (3.3) and run both phases again |
| `DIFF` in 3.6 | See "What to expect" in 3.6 |

## 4. Files

```
model_candidates/
├── README.md                          this document
├── run_rf_knn.py                      RF and k-NN (3.4)
├── run_lightgbm_mlp_catboost.py       LightGBM, MLP and CatBoost (3.5)
├── compare_with_reference.py          compares a new run with reference/ (3.6)
├── run_svm_tuning.py                  RBF-SVM tuning, 90 configurations (section 7)
├── rf_final_330d/                     final 330-feature RF, Closed95/Binary/Open96 on S1 (section 6)
│   ├── README_KO.md                   the teammate's handoff notes (Korean)
│   ├── replay.py                      retrains the three frozen RF models and scores Test
│   ├── train_validation_features.npz  330 features, Train + Validation (25 MB)
│   ├── test_features.npz              330 features, Test (3.6 MB)
│   ├── record_manifest.csv            which trace is in which split and used for training
│   ├── evidence/                      selection records frozen before Test, and the recorded Test means
│   ├── prepare_handoff.py             rebuilds record_manifest.csv (audit only; needs the teammate's paths)
│   └── requirements.txt               the teammate's package versions
├── requirements.txt                   package versions of the recorded runs
├── notebooks/                         the Colab notebooks the results came from (3.7)
│   ├── rf_knn_colab.ipynb
│   └── lightgbm_mlp_catboost_colab.ipynb   (with outputs)
└── reference/                         recorded results
    ├── rf_knn/                        run of 2026-10-31 (Python 3.13.18)
    ├── lightgbm_mlp_catboost/         run of 2026-10-24 (Python 3.13.16)
    └── svm_tuning/                    run of 2026-12-06 (Python 3.14.4, scikit-learn 1.9.1)
```

- Each script is the `%%writefile` cell of its notebook. Only the default input and output paths were changed (the notebooks use Colab's `/content/...`). `--data-dir` and `--out` override them. Inside `lightgbm_mlp_catboost_colab.ipynb`, the same script is still written as `run_wf_three_models.py`, its original name.
- New runs write to `main_project/results/model_candidates/`, which git does not track.
- `reference/` keeps the summary tables, the Validation search (`candidate_search.csv`), the frozen choices and the input hashes. Per-trace predictions and confusion matrices are left out to keep the repository small; a run writes them to its output folder.

## 5. Not yet included

- The original code of the RBF-SVM tuning on slide 4 (S1 accuracy 41.29% → 44.24%). `run_svm_tuning.py` (section 7) redoes the same kind of search with our own grid.
- Code for the data team's baseline runs in `../data/experiment_results.csv`. `run_svm_tuning.py` does reproduce its RBF-SVM row (section 7).
- Code that builds the 330 RF features from the raw traces. `rf_final_330d/` ships the finished feature arrays instead; the extraction scripts are listed in its `README_KO.md`.

## 6. Final Random Forest, 330 features (`rf_final_330d/`)

The RF side of the "RF vs. LightGBM" comparison on slide 4. A teammate built 330 features and froze three RF models on the S1 split:

| Task | Training data | RF settings |
|---|---|---|
| Closed95 | 11,400 monitored Train traces, plus one time-scaled copy of each | 800 trees, `max_features=16`, `min_samples_leaf=1` |
| Binary | all 17,400 Train traces, plus copies | same, unmonitored class weight 0.5 |
| Open96 | all 17,400 Train traces, plus copies | same, background class weight 0.5 |

- **Features.** Each trace is cut to the first 55.5 s; its first 50 packets are dropped, and the rest is cut to 50 s. From that: 266 cleaned features, 32 burst-timing features and 32 per-direction burst duration and gap features.
- **Augmentation.** Train only: each trace gets one copy with its timestamps scaled by a random factor between 0.9 and 1.1.
- **Selection.** The 330-feature set was chosen by URL-grouped CV on Train and by Validation. The class weight 0.5 was chosen from 0.5, 1 and 2 by Validation Macro-F1 (`evidence/`).
- **Scoring.** Each model is retrained with seeds 20261022, 20261023 and 20261024 and scored on Test. Validation is never added to training, and no threshold is tuned.
- **Caveat.** The teammate marks these Test results as exploratory, because Test had been looked at earlier in the project.

**Recorded Test results, mean of three seeds** (`evidence/closed95_test_summary.json`, `evidence/open_tasks_test_summary.json`):

| Task | Result |
|---|---|
| Closed95 | accuracy 60.47%, Macro-F1 57.84% |
| Binary | TPR 88.55%, FPR 30.67%, precision 84.58%, F1 86.52% |
| Open96 | Macro-F1 46.48%, exact-site TPR 37.33%, FPR 0.68%, precision 94.91% |

> **Slide 4.** The slide's RF column (Closed95 accuracy 59.84%, Open96 site TPR 47.03% and FPR 8.30%, Binary TPR 88.55% and FPR 32.00%) comes from an earlier run of this RF line. This package is the frozen, reproducible version, and the table above is what it gives. Closed95 and Binary are close to the slide, and LightGBM (68.63% / 57.13% / 2.60% / 93.03% / 25.15% on the slide) is still better on all of them. Open96 differs: this version trades site TPR (37.33%) for a much lower FPR (0.68%), below LightGBM's 2.60%.

**Reproduce.** Use the environment from 3.2; `replay.py` requires scikit-learn 1.6.1 exactly. From `main_project/model_candidates/`:

```bash
shasum -a 256 rf_final_330d/*.npz rf_final_330d/record_manifest.csv
.venv/bin/python rf_final_330d/replay.py --dry-run
.venv/bin/python rf_final_330d/replay.py --task all --output-dir ../results/model_candidates/rf_final_330d
```

- **Hashes.** The first command must print:
  ```
  2203b711f3210bb5f67a18d8afaf48801059523faeaaac7edb0fe186b9785c88  rf_final_330d/test_features.npz
  3b5b6e5bbe6680145c3c07a0dd3c03e38534cf29c2795bb4bcb8ffde0bdf2767  rf_final_330d/train_validation_features.npz
  2b5d6b02ddb9bab48f1eacdf375fbf036313dd46e0b9b20164bc95b94ff95389  rf_final_330d/record_manifest.csv
  ```
- **Dry run.** `--dry-run` checks the hashes, the splits and URL leakage, prints `VERIFIED {...}` and stops without training.
- **Full run.** The last command trains 3 tasks × 3 seeds, with 4 threads each. It prints `RESULT` per model and ends with `MEAN`, the per-task averages, which should match the table above. It writes `metrics.csv` and per-model Test predictions.
- **Output folder.** It must not exist yet. To run again, choose a new name or delete the old folder.
- **Run time.** The selection records show 100–150 s per Binary or Open96 model.

## 7. RBF-SVM tuning (`run_svm_tuning.py`)

Slide 4 says that tuning the RBF-SVM over "90 configurations of transforms, C and gamma" raised S1 accuracy from 41.29% to 44.24%. The original tuning code was not available, so this script redoes the search on Closed95 with the 20 B3 features. Its grid is our own, fixed in the script before any run:

| Setting | Values |
|---|---|
| Transform | standardize; `log1p` then standardize; quantile transform to a normal distribution |
| `C` | 0.3, 1, 3, 10, 30, 100 |
| `gamma` | `scale`, 0.01, 0.03, 0.1, 0.3 |

3 × 6 × 5 = 90 configurations. It follows the rules in section 2:

1. Every configuration is fitted on Train and scored on Validation.
2. The one with the highest Validation accuracy is written to `frozen_selection.json`. Ties go to the higher Macro-F1.
3. The selected configuration and the data team's baseline (standardize, `C=10`, `gamma=scale`) are then refitted on Train and scored once on Test.

The baseline reproduces the data team's recorded RBF-SVM row in `../data/experiment_results.csv` exactly: S1 Validation 42.63%, Test 39.45%. Because the grid differs from the original, the tuned numbers need not equal the slide's 41.29% → 44.24%. What the script can show is whether tuning gives a gain of the same size.

**Result** (run of 2026-12-06 on the Linux lab server with Python 3.14.4 and scikit-learn 1.9.1, `--protocols S1 S0`; files in `reference/svm_tuning/`, all 180 Validation scores in `candidate_search.csv`):

| Protocol | Configuration | Validation accuracy | Test accuracy | Test Macro-F1 |
|---|---|---:|---:|---:|
| S1 | baseline: standardize, `C=10`, `gamma=scale` | 42.63% | 39.45% | 36.84% |
| S1 | selected: `log1p` + standardize, `C=30`, `gamma=scale` | 45.08% | **41.71%** (+2.26 pp) | 39.23% |
| S0 | baseline: standardize, `C=10`, `gamma=scale` | 58.04% | 56.04% | 55.82% |
| S0 | selected: `log1p` + standardize, `C=100`, `gamma=0.1` | 65.05% | **63.75%** (+7.71 pp) | 63.50% |

- **Size of the gain.** Tuning gains 2.3 pp on S1. The slide's original tuning gained 3.0 pp (41.29% → 44.24%).
- **Limited generalization.** The tuned S1 accuracy is still far below S0. On the same 20 B3 features it is level with LightGBM (41.58%), and far below the final multi-view LightGBM (70.11%). This supports the slide's conclusion: tuning helped, but generalization to unseen URLs remained limited.
- **Baselines.** Both reproduce the data team's recorded values exactly.

**Run.** From `main_project/model_candidates/`, with the environment from 3.2:

```bash
.venv/bin/python run_svm_tuning.py                    # S1 only
.venv/bin/python run_svm_tuning.py --protocols S1 S0  # both protocols
```

- **Parallel fits.** `--jobs` sets how many configurations are fitted in parallel, one thread each (default 8).
- **Run time.** A 3-configuration test run on S1 took 37 s on a laptop. The full grid takes longer, mostly for large `C`.
- **Output.** The console ends with one `Test accuracy` line each for the baseline and the selected configuration, then `DONE <output folder>`. The script writes `candidate_search.csv`, `frozen_selection.json`, `test_results.csv` and `environment_and_hashes.json` to `main_project/results/model_candidates/svm_tuning/`. Then run `python3 compare_with_reference.py` (3.6) to compare them with `reference/svm_tuning/`.
