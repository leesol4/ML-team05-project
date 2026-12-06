# Breaking the TrafficSliver Defense (Extra Credit)

This project attacks Tor traffic protected by TrafficSliver, a defense that splits each page load across several circuits. It retrains and evaluates the final models for three tasks on the BigEnough XL dataset with TrafficSliver BWR splitting. Closed95 classifies traffic from 95 monitored sites. Open96 also recognizes an unmonitored class. Binary predicts whether traffic comes from a monitored site.

## 1. Results

The baseline and final models were evaluated on the **same XL Test data**. The baselines are Multi-view10 for Closed95 and Open96 (`XL008` and `XL009`), and LightGBM with 20 B3 features for Binary (`XL001`).

| Task | Metric | Baseline | Final model | Change |
| --- | --- | ---: | ---: | ---: |
| Closed95 | Accuracy | 13.35% | **21.92%** | **+8.57 pp** |
| Open96 | Site identification rate | 4.35% | **12.16%** | **+7.81 pp** |
| Open96 | Observed false positive rate (FPR) | 3.04% | 2.89% | −0.15 pp |
| Binary | Monitored-class F1 | 57.63% | **66.91%** | **+9.28 pp** |

- Each Open96 model sets its own threshold on XL Validation at a target FPR of 3%. The table reports the FPR observed on XL Test.
- Other final Test metrics: Closed95 Macro-F1 21.50%; Open96 site precision 53.45% and site F1 19.82%; Binary TPR 67.08% and FPR 33.44%. All values are in [`reference/expected.json`](reference/expected.json).
- Comparison with prior work: the TrafficSliver paper (Cadena et al., CCS 2020) reports closed-world accuracy against TrafficSliver-Net of 5.02% for k-NN, 5.18% for CUMUL, 15.44% for k-FP and 8.07% for DF. Our final Closed95 accuracy is 21.92%. The paper used a different dataset and setup, so treat this as a reference point rather than a direct comparison.

## 2. Method

Each `.cell` fragment is one model input. For Round2 features and the 1D CNN, read cells up to 55.5 seconds, apply any leading-cell removal specified for the model, reset the first remaining timestamp to zero, and keep cells through 50 seconds of relative time.

- **Binary.** Keep the leading cells and add 16 short-window statistics to the 347 Round2 features. LightGBM estimates the probability that the fragment comes from a monitored site. Classify it as monitored at a probability of 0.5 or higher.
- **Site classification.** Two LightGBM models use Round2 features and short-window statistics computed after dropping the first 10 cells, along with B3 features from the raw input. One adds length-normalized features and the other relative-segment features, and each estimates a probability for each site. The 1D CNN uses cell directions and interarrival times. For fragments longer than 1,024 cells, it uses the first and last 512 cells.
- **Closed95.** Combine the per-site probabilities with a weight of 50% for the CNN and 25% for each LightGBM model. Select the site with the highest combined probability.
- **Open96.** Multiply the per-site probabilities from the CNN and the relative-segment LightGBM by the Binary monitored probability, then average the two products. If the top score exceeds the threshold set on XL Validation, predict that site. Otherwise, predict the unmonitored class.
- The candidates were selected by cross-validation on the smaller S dataset before the XL run. The pre-registered protocols are in `experiment_*/configs/protocol.md`, and the locked choices are in `experiment_*/records/`.

## 3. Data and splits

BigEnough XL with TrafficSliver BWR splits every page visit into five `.cell` fragments. Each fragment is classified on its own.

| Split | Visits (monitored / unmonitored) | Fragments (monitored / unmonitored) |
|---|---|---|
| Train | 11,400 / 11,400 | 57,000 / 57,000 |
| Validation | 3,800 / 3,800 | 19,000 / 19,000 |
| Test | 3,800 / 3,800 | 19,000 / 19,000 |
| Total | 19,000 / 19,000 | 95,000 / 95,000 |

- All five fragments of a visit stay in the same split, and each visit goes into the same split as in the original experiment ([`reference/partition_xl.csv`](reference/partition_xl.csv)).
- The 95 monitored sites appear in every split.
- The code checks the SHA-256 of both input archives and of the split file before it uses them.

## 4. Metrics

| Task | Metric | File |
|---|---|---|
| Closed world (Closed95) | Accuracy (and Macro-F1) | `experiment_sequence/runs/XL/closed/test_metrics.json` |
| Open world (Open96) | Site identification rate, FPR, site precision | `experiment_sequence/runs/XL/open/test_metrics.json` |
| Open world (Binary) | Monitored-class F1, TPR, FPR, ROC AUC, average precision | `experiment_sequence/runs/XL/binary/test_metrics.json` |

The Open96 site identification rate is the share of monitored fragments for which the model **identifies the correct site**. Thresholds are set on XL Validation and applied unchanged to XL Test.

## 5. Reproduce

This section is a complete walkthrough. You do not need any other document. Commands are for a terminal on macOS or Linux; on Windows, use WSL (Ubuntu) and follow the Linux instructions. Google Colab is covered in 5.6.

### 5.0 What you need

| Item | Details |
|---|---|
| Computer | macOS or Linux with at least 8 GB of free disk space. Only the CPU is used (4 threads), so a laptop works |
| Time | Several hours. The models train one at a time with 4 threads, as fixed in the protocol, so more cores do not make it faster |
| Data | `mon.zip` and `unmon.zip` (BigEnough XL with TrafficSliver BWR), from the course's `extra credit` folder. Not in this repository (5.3) |
| Python | 3.11 or later; 3.13 matches the original run (5.2) |

### 5.1 Get the code

```bash
git clone https://github.com/leesol4/ML-team05-project.git
cd ML-team05-project/extra_credit
```

Run every command in this section from inside `extra_credit/`.

### 5.2 Create the Python environment (once)

**Step 1. Get Python 3.13.** The reference scores were recorded with Python 3.13, and the exact package versions in `requirements-recorded.txt` need it. Check what you have:

```bash
python3 --version
```

If it is not 3.13, install 3.13 with [uv](https://docs.astral.sh/uv/). It installs into your home folder and does not need administrator rights or change your system Python.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.local/bin/env           # or open a new terminal
uv python install 3.13
```

**Step 2. Create the environment** in `extra_credit/.venv`. Use the line that matches Step 1.

```bash
python3 -m venv .venv                          # if python3 is already 3.13
"$(uv python find 3.13)" -m venv .venv         # if you installed 3.13 with uv
```

**Step 3. (Linux only) Install the CPU build of PyTorch first.** Without this, pip downloads the much larger GPU build (several GB), which this project does not use.

```bash
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
```

**Step 4. Install the other packages** at the versions of the original run:

```bash
.venv/bin/python -m pip install -r requirements-recorded.txt
```

If this fails (for example on a Python version other than 3.13), install the flexible version ranges instead. Results can then differ slightly from the reference (5.5).

```bash
.venv/bin/python -m pip install -r requirements.txt
```

**Step 5. (macOS only)** If LightGBM later reports that it cannot find OpenMP (`libomp`), run `brew install libomp` ([Homebrew](https://brew.sh)).

**Step 6. Check it.**

```bash
sh run.sh info
```

This prints the Python version and the package versions. `run.sh` uses `.venv` automatically; you do not need to activate it.

### 5.3 Add the data

The two archives come from the course's Google Drive folder `extra credit`. That folder holds several dataset sizes; this project uses only the XL pair, **`mon.zip` and `unmon.zip`** (not `mon_25`, `mon_50.zip`, `mon_75.zip` or the `unmon_<number>.zip` files).

**Step 1. Download the two files.** Either download `mon.zip` and `unmon.zip` directly from the folder, or download the whole folder. Google Drive then gives you a ZIP named like `extra credit-<date>-1-001.zip` (large folders come in several parts: `-1-001`, `-2-002`, …).

**Step 2. Put them in `experiment_expansion_v3/inputs/`. Do not unzip `mon.zip` and `unmon.zip` themselves**; the code reads them as ZIP files.

```bash
mkdir -p experiment_expansion_v3/inputs
# if you downloaded the two files directly:
mv ~/Downloads/mon.zip ~/Downloads/unmon.zip experiment_expansion_v3/inputs/
# if you downloaded the whole folder (repeat for each part until both files are found):
unzip -j "/path/to/extra credit-<date>-1-001.zip" "extra credit/mon.zip" "extra credit/unmon.zip" -d experiment_expansion_v3/inputs/
```

The result should be:

```
extra_credit/experiment_expansion_v3/inputs/
├── mon.zip
└── unmon.zip
```

**Step 3. Check the files.** Do this after the download or copy has completely finished (for example, after `scp` to a server reaches 100%). A partly copied file has the wrong hash, and the code refuses to run with `Input SHA-256 differs`. Each file should be the size shown below:

```bash
shasum -a 256 experiment_expansion_v3/inputs/*.zip      # Linux: sha256sum experiment_expansion_v3/inputs/*.zip
```

| File | Size (bytes) | SHA-256 |
|---|---|---|
| `mon.zip` | 344,821,128 | `4580b4f5e1ff3bcbe03e1e6089e786b4631e7e7445417596cb5f7465c72a0338` |
| `unmon.zip` | 366,421,407 | `89946614f9c1662a5a9ce3adbb8c73be331550e272e58cf0be6e3c5aa3865171` |

The split (`reference/partition_xl.csv`) is already in the repository.

### 5.4 Run

**Step 1. Start the run.** On a remote server, start it inside `tmux` so that it keeps going if your connection drops (on a laptop, keep the terminal open and the computer awake). Start it **once**; a second run at the same time stops immediately with a lock error.

```bash
tmux new -s ec                       # remote server only
sh run.sh all 2>&1 | tee run_all.log
```

To leave the run in the background in tmux, press `Ctrl+b`, then `d`; to return, `tmux attach -t ec`. Do not type into the window where the run is going; `Ctrl+c` there stops it.

`sh run.sh all` runs four stages in order:

| Stage | What it does | Message when it starts or ends |
|---|---|---|
| `prepare` | Checks the archives and the split, reads all 190,000 fragments | ends with `XL archives, 190,000 fragments and 38,000 frozen visits verified.` |
| `train` | Builds features and trains the Binary LightGBM, two site LightGBM models and the 1D CNN | starts with `XL train` |
| `evaluate` | Sets the Open96 threshold on XL Validation and locks it, then scores XL Test | `Scoring XL Validation and locking Open thresholds.`, then `Scoring XL Test with frozen Validation thresholds.` |
| `verify` | Checks the saved predictions and compares the Test metrics with the reference | one line per metric, with `reference=` and `delta=` |

**Step 2. Watch the progress** from a second terminal:

```bash
ps -eo args | grep -c "[r]eproduce.py"      # 1 = running, 0 = finished or stopped
tail -n 5 run_all.log
```

During `train`, each model prints one line when it starts, `starting <model>`, and nothing when it ends; the next `starting` line means the previous model finished. A model can train for a long time without new output. Its own progress log is `attempt_01.log` in its run folder:

| Model (`starting …`) | Progress log |
|---|---|
| `XL-final-binary` (Binary LightGBM) | `experiment_improvement/runs/XL-final-binary/attempt_*.log` |
| `XL-normalized-final`, `XL-proportional-final` (site LightGBM) | `experiment_length_adaptive/runs/<model>/attempt_*.log` |
| `XL-timing_drop0-final` (1D CNN; one line per epoch) | `experiment_sequence/runs/<model>/attempt_*.log` |

```bash
ls -d experiment_*/runs/XL-*                      # models started so far
tail -n 3 experiment_length_adaptive/runs/XL-proportional-final/attempt_*.log
```

A finished model has a `fit.json` in its folder with its training time (`"seconds"`).

**Step 3. Check the result.** The run is finished when `run_all.log` ends with the `verify` lines and the line `XL Open cutoff @ 3% Validation FPR: …`. Each `verify` line shows the new value, the reference value and the difference in percentage points, for example:

```
closed accuracy       0.219158  reference=0.219158  delta=+0.00000 pp
```

The same comparison is saved in `experiment_sequence/runs/XL/reproduction_check.json` (`largest_test_delta_pp` is the largest difference). The final predictions and metrics are in `experiment_sequence/runs/XL/{closed,open,binary}/`.

**Step 4 (optional). Check again later** without retraining:

```bash
sh run.sh verify                      # recheck the saved predictions and print the comparison
sh run.sh verify --max-delta-pp 1     # also fail if any Test metric differs from the reference by more than 1 pp
```

**Stopping and resuming.** If the run stops for any reason, run `sh run.sh all` again from the same folder. Finished stages are skipped after their saved files are checked against their hashes. You can also run one stage at a time: `sh run.sh prepare`, `sh run.sh train`, `sh run.sh evaluate`, `sh run.sh verify`.

### 5.5 Reproducibility

- Seeds, thread counts, model settings and the split are fixed. The XL Validation thresholds are locked before Test is scored, and Test refuses to run if the models or scoring code differ from the Validation lock.
- The reference scores were recorded on macOS ARM64 with Python 3.13 and the versions in [`requirements-recorded.txt`](requirements-recorded.txt). An exact match (`sh run.sh verify --max-delta-pp 0`) is expected only on that platform. On another CPU or operating system, LightGBM and PyTorch can give slightly different numbers; compare with a small tolerance (`--max-delta-pp 1` covers the run below).
- **Retraining check on Linux.** We reran `sh run.sh all` from the two archives on a 128-core Linux server (Python 3.13, `requirements-recorded.txt` with the CPU build of PyTorch). Binary matched the reference exactly. The site tasks, which include the 1D CNN, moved slightly: Closed95 accuracy 21.66% (reference 21.92%, −0.25 pp), Open96 site identification rate 11.56% (12.16%, −0.60 pp) at an observed FPR of 3.04% (2.89%), and site F1 18.98% (19.82%, −0.84 pp, the largest difference). The gains over the baselines in section 1 remain (+8.31 pp for Closed95, +7.21 pp for Open96, +9.28 pp for Binary).

### 5.6 Google Colab

Select a CPU runtime. Upload `mon.zip` and `unmon.zip` to a folder `bwr` in your Google Drive (`MyDrive/bwr/`), then run this cell. If the repository is private, upload the `extra_credit` folder to Colab instead of cloning it.

```python
from google.colab import drive
drive.mount('/content/drive')
!git clone https://github.com/leesol4/ML-team05-project.git /content/ML-team05-project
%cd /content/ML-team05-project/extra_credit
!mkdir -p experiment_expansion_v3/inputs
!cp /content/drive/MyDrive/bwr/mon.zip /content/drive/MyDrive/bwr/unmon.zip experiment_expansion_v3/inputs/
!sha256sum experiment_expansion_v3/inputs/*.zip
%pip install -r requirements.txt
!sh run.sh all
```

Colab's Python version usually differs from 3.13, so this uses `requirements.txt`, and small differences from the reference are expected. A free Colab session can end before a run of several hours finishes. To resume later, copy the `extra_credit` folder to Drive before the session ends, copy it back in the next session and run `!sh run.sh all` again.

### 5.7 Troubleshooting

| Problem | Cause and fix |
|---|---|
| `Place mon.zip in experiment_expansion_v3/inputs/` | The archive is missing or in the wrong folder. See 5.3 Step 2. |
| `Input SHA-256 differs: mon.zip` (or `unmon.zip`) | The file is incomplete (still downloading or copying, or the transfer stopped), was unzipped and re-zipped, or is from another dataset size. Compare its size with 5.3 Step 3 (`ls -l experiment_expansion_v3/inputs/`); if it is smaller, wait for the copy to finish or copy it again. Nothing is written before this check, so just run `sh run.sh all` again. |
| `BlockingIOError` or `Resource temporarily unavailable` at the start | Another run is already going in this folder. Check with `ps -eo args \| grep "[r]eproduce.py"`. |
| pip cannot install `requirements-recorded.txt` | Your Python is not 3.13. Use Python 3.13 (5.2 Step 1), or install `requirements.txt` instead. |
| Linux: pip downloads several GB of `nvidia-*` packages | You skipped 5.2 Step 3. Run `rm -rf .venv` and start 5.2 again from Step 2. |
| macOS: LightGBM cannot load `libomp` | Run `brew install libomp`. |
| `Models or evaluation code differ from the Validation lock` | Code or a model changed after the Validation thresholds were locked. Use an unmodified copy of the repository. To start over, move the `runs/` and `data/` folders inside each `experiment_*` folder somewhere else and run `sh run.sh all` again. Do not delete the `records/` folders; they hold the frozen choices. |

## 6. Repository layout

```
extra_credit/
├── README.md                    this document
├── run.sh, reproduce.py         entry point and stage driver (prepare, train, evaluate, verify)
├── requirements.txt             dependencies (requirements-recorded.txt: versions used in the original run)
├── reference/                   input hashes, reference Test scores (expected.json) and the frozen XL split (partition_xl.csv);
│                                s_stage/: recorded S-stage CV and Test results (slides 13–14); xl_baseline_comparison.json
├── data/README.md               input data guide (the data itself is not in the repository)
├── experiment_expansion_v3/     reading the archives, base features (B3, Round2), metrics, LightGBM settings (configs/)
├── experiment_improvement/      short-window features and Binary LightGBM; protocol and locked feature sets
├── experiment_length_adaptive/  length-normalized and relative-segment features, site LightGBM models; locked candidates
└── experiment_sequence/         CNN inputs (directions, interarrival times), CNN training, prediction checks, tests
```

Each `experiment_*` package keeps its protocol in `configs/` and its locked choices in `records/`. A run writes caches to `experiment_*/data/`, models and predictions to `experiment_*/runs/`, and logs to `experiment_*/records/`. None of these outputs are in the repository.

## 7. Limitations

- XL Test contains the S Test visits, and those scores were already known when the candidates were chosen on S. The candidates were frozen before the XL run, but independent confirmation would need new data.
- The comparison with the TrafficSliver paper uses a different dataset and setup.
- A matched comparison with undefended traffic was deferred because the undefended source data were unavailable.
- Each fragment is classified on its own. Combining the five fragments of a visit was outside the scope of this experiment.
