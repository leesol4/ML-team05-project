# TrafficSliver BWR

This package retrains and evaluates the final models for three tasks on BigEnough XL. Closed95 classifies traffic from 95 monitored sites. Open96 also recognizes an unmonitored class. Binary predicts whether traffic comes from a monitored site.

## Prepare the data

Create `experiment_expansion_v3/inputs/` and place `mon.zip` and `unmon.zip` there. Keep both ZIP files compressed. The code checks that both files match the ones used in the original experiment.

Keep all five fragments from a single website visit together in the training, validation, or test set. Each visit goes into the same set as in the original experiment. [Input file checks and reference scores](reference/expected.json) · [Training, validation, and test assignments](reference/partition_xl.csv)

## Run locally

Use Python 3.11 or later on macOS or Linux. On Windows, use WSL. Make sure you have at least 8 GB of free disk space and run these commands from the repository root.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
sh run.sh all
```

On macOS, run `brew install libomp` if LightGBM cannot find OpenMP. See the recorded environment file for the package versions used in the original experiment. [Recorded environment](requirements-recorded.txt)

## Run on Google Colab

Select a CPU runtime. Upload the ZIP that includes the dataset to `MyDrive/bwr/` in Google Drive, then run this cell.

```python
from google.colab import drive
from zipfile import ZipFile

drive.mount('/content/drive')
with ZipFile('/content/drive/MyDrive/bwr/bwr_reproduction_xl_with_data.zip') as package:
    package.extractall('/content')
%cd /content/bwr_reproduction_xl
%pip install -r requirements.txt
!sh run.sh all
```

## Methods

Each `.cell` fragment is one model input. For Round2 and the 1D CNN, read cells up to 55.5 seconds. Apply any leading-cell removal specified for the model, reset the first remaining timestamp to zero, and keep cells through 50 seconds of relative time.

- **Binary.** Keep the leading cells and add 16 short-window statistics to the 347 Round2 features. LightGBM estimates the probability that the fragment comes from a monitored site. Classify it as monitored at a probability of 0.5 or higher.
- **Site classification.** The LightGBM models use Round2 features and short-window statistics computed after dropping the first 10 cells, along with B3 features from the raw input. Each model adds either length-normalized features or relative-segment features to estimate a probability for each site. The 1D CNN uses cell directions and interarrival times. For fragments longer than 1,024 cells, it uses the first and last 512 cells.
- **Closed95.** Combine the per-site probabilities with a weight of 50% for the CNN and 25% for each LightGBM model. Select the site with the highest combined probability.
- **Open96.** Multiply the per-site probabilities from the CNN and the relative-segment LightGBM by the Binary monitored probability, then average the two products. If the top score exceeds the threshold set on XL Validation, predict that site. Otherwise, predict the unmonitored class.

## XL performance improvements

The baseline and final models were evaluated on the **same XL Test data** with TrafficSliver BWR. The baselines are Multi-view10 for Closed95 and Open96 (`XL008` and `XL009`), and LightGBM with 20 B3 features for Binary (`XL001`).

| Task | Metric | Baseline | Final model | Change |
| --- | --- | ---: | ---: | ---: |
| Closed95 | Accuracy | 13.35% | **21.92%** | **+8.57 pp** |
| Open96 | Site identification rate | 4.35% | **12.16%** | **+7.81 pp** |
| Open96 | Observed false positive rate (FPR) | 3.04% | 2.89% | −0.15 pp |
| Binary | Monitored-class F1 | 57.63% | **66.91%** | **+9.28 pp** |

The Open96 site identification rate is the share of monitored fragments for which the model **identifies the correct site**. Each Open96 model sets its own threshold on XL Validation at a target FPR of 3%. The table reports the FPR observed on XL Test. [All final metrics](reference/expected.json)

## Check results and resume a run

`sh run.sh all` checks the data, trains on XL Train, sets the threshold on XL Validation, and evaluates on XL Test. To resume an interrupted run, rerun the same command from the same directory. Save the working directory to Drive before ending a Colab session.

After the run, check `experiment_sequence/runs/XL/reproduction_check.json` for differences between the test metrics and the reference scores. `sh run.sh verify` checks the saved predictions again. Use `sh run.sh verify --max-delta-pp 0` to check for an exact match through the command's exit status.

## Repository layout

| File or directory | Purpose |
| --- | --- |
| [`run.sh`](run.sh), [`reproduce_xl.py`](reproduce_xl.py) | Environment setup and XL reproduction commands |
| [`requirements.txt`](requirements.txt), [`requirements-recorded.txt`](requirements-recorded.txt) | Dependencies and the versions used in the original experiment |
| [`experiment_expansion_v3/`](experiment_expansion_v3/) | Read the data, extract base features, and calculate metrics |
| [`experiment_improvement/`](experiment_improvement/) | Extract short-window features and train Binary LightGBM |
| [`experiment_length_adaptive/`](experiment_length_adaptive/) | Extract length-normalized and relative-segment features and train the site classifiers with LightGBM |
| [`experiment_sequence/`](experiment_sequence/) | Process directions and interarrival times, train the CNN, and verify predictions |
| [`reference/`](reference/) | Input file checks, XL split assignments, and final scores |

A run writes test predictions and metrics for each task to `experiment_sequence/runs/XL/`.
