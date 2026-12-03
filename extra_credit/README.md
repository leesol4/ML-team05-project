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

### 5.1 Setup

Use Python 3.11 or later on macOS or Linux (use WSL on Windows), with at least 8 GB of free disk space. The input data are not in the repository; [`data/README.md`](data/README.md) explains where to put `mon.zip` and `unmon.zip`. Run every command from **inside `extra_credit/`**.

```sh
cd extra_credit
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

On macOS, run `brew install libomp` if LightGBM cannot find OpenMP. `requirements.txt` allows a range of versions so that it installs on Colab and most machines. To match the original experiment as closely as possible, install the exact versions it used instead:

```sh
.venv/bin/python -m pip install -r requirements-recorded.txt
```

### 5.2 Run

```sh
sh run.sh all        # check the data → train on XL Train → set thresholds on XL Validation → evaluate on XL Test → verify
sh run.sh verify     # check the saved predictions again
sh run.sh info       # print the Python and package versions
```

- **Resuming.** Rerun the same command from the same directory. Finished stages are skipped after their hashes are checked.
- **Run time.** LightGBM and the CNN use four CPU threads and train one model at a time, as registered in the protocol, so more cores do not shorten the run. Expect several hours.
- After the run, `experiment_sequence/runs/XL/reproduction_check.json` lists the differences between the Test metrics and the reference scores.

### 5.3 Google Colab

Select a CPU runtime and upload `mon.zip` and `unmon.zip` to `MyDrive/bwr/` in Google Drive. Then run this cell. If the repository is private, upload the `extra_credit` folder to Colab instead of cloning it.

```python
from google.colab import drive
drive.mount('/content/drive')
!git clone https://github.com/leesol4/ML-team05-project.git /content/ML-team05-project
%cd /content/ML-team05-project/extra_credit
!mkdir -p experiment_expansion_v3/inputs
!cp /content/drive/MyDrive/bwr/mon.zip /content/drive/MyDrive/bwr/unmon.zip experiment_expansion_v3/inputs/
%pip install -r requirements.txt
!sh run.sh all
```

Save the working directory to Drive before ending a Colab session if you want to resume later.

### 5.4 Reproducibility

- Seeds, thread counts, model settings and the split are fixed. The XL Validation thresholds are locked before Test is scored, and Test refuses to run if the models or scoring code differ from the Validation lock.
- The reference scores were recorded on macOS ARM64 with Python 3.13 ([`requirements-recorded.txt`](requirements-recorded.txt)). An exact match (`sh run.sh verify --max-delta-pp 0`) is expected only on the same platform. On another CPU or operating system, LightGBM and PyTorch can give slightly different numbers. Use `--max-delta-pp` with a small tolerance there.

## 6. Repository layout

```
extra_credit/
├── README.md                    this document
├── run.sh, reproduce.py         entry point and stage driver (prepare, train, evaluate, verify)
├── requirements.txt             dependencies (requirements-recorded.txt: versions used in the original run)
├── reference/                   input hashes, reference Test scores (expected.json) and the frozen XL split (partition_xl.csv)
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
