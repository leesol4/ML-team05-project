<div align="center">

# Website Fingerprinting on Tor

**ML Team 05** · Identifying which website a Tor user visits from encrypted traffic alone

![Python](https://img.shields.io/badge/Python-3.9--3.13-3776AB?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-4.6.0-2E8B57)
![PyTorch](https://img.shields.io/badge/PyTorch-1D_CNN-EE4C2C?logo=pytorch&logoColor=white)
![Reproduced](https://img.shields.io/badge/retrained_from_raw_data-verified-success)
![Platform](https://img.shields.io/badge/platform-macOS%20%7C%20Linux-lightgrey)

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results_overview_dark.png">
  <img alt="Test results. Main project: 1129 (geometric mean) vs 1122 (arithmetic mean): S1 Closed95 accuracy 70.11% vs 68.63%, Macro-F1 67.45% vs 65.76%, S1 Open96 TPR(site) 57.74% vs 57.13%, S0 Closed95 accuracy 94.74% vs 94.70%. Extra credit: final model vs baseline: Closed95 accuracy 21.92% vs 13.35%, Open96 site identification 12.16% vs 4.35%, Binary monitored F1 66.91% vs 57.63%." src="assets/results_overview_light.png">
</picture>

## Projects

| | [**Main project**](main_project/README.md) | [**Extra credit**](extra_credit/README.md) |
|---|---|---|
| **Task** | Website fingerprinting on the course dataset: 95 monitored sites plus unmonitored traffic | The same attack against traffic protected by the TrafficSliver defense, which splits each page load across five circuits |
| **Approach** | 10 LightGBM models on 10 views of each trace, combined with a **geometric mean** | LightGBM on engineered features and a **1D CNN** on packet directions and timing, blended |
| **Headline (Test)** | S1 Closed95 accuracy **70.11%** (+1.48 pp) · S0 Closed95 **94.74%** · S1 Open96 TPR(site) **57.74%** at 2.60% FPR | Closed95 accuracy **21.92%** (+8.57 pp) · Binary F1 **66.91%** (+9.28 pp) |
| **Retraining check** | Largest difference from reported values: **0.14 pp** | Largest difference from reported values: **0.84 pp** |
| **Run time** | Under 1 hour on a 128-core server · 5–10 min with the probability bundle | Several hours on CPU (4 threads) |

S0 tests on repeated visits to URLs seen in training; S1 tests on URLs never seen in training. Closed95 has only monitored traffic; Open96 adds an unmonitored class.

## How it works

**Main project.** Each trace is cut into ten views. One LightGBM classifier per view gives class probabilities, and the geometric mean rewards classes that several views agree on.

```mermaid
flowchart LR
    A[Tor trace] --> B[Clean<br/>drop first 50 packets<br/>keep 50 s]
    B --> C[10 views<br/>full · no-size · first 300/1k/3k<br/>last 100/300/1k/3k · middle 1k–3k]
    C --> D[10 × LightGBM<br/>347 features each]
    D --> E[Geometric mean<br/>of probabilities]
    E --> F[Closed95 · Open96 · Binary]
```

**Extra credit.** Each of the five fragments of a page visit is classified on its own.

```mermaid
flowchart LR
    A[TrafficSliver fragment] --> B[Round2 + short-window<br/>+ length-adaptive features]
    A --> C[Directions and<br/>interarrival times]
    B --> D[LightGBM<br/>Binary + 2 site models]
    C --> E[1D CNN]
    D --> F[Weighted blend]
    E --> F
    F --> G[Closed95 · Open96 · Binary]
```

## Quick start

```bash
git clone https://github.com/leesol4/ML-team05-project.git
cd ML-team05-project/main_project      # or: cd ML-team05-project/extra_credit
```

Then follow section 5 of that folder's README. It is a complete walkthrough: Python setup, where to get the data, how to run, how to read the results, and fixes for common problems.

## Repository layout

```
ML-team05-project/
├── main_project/    multi-view LightGBM ensemble: code, frozen configs, reported results, split and derived data
├── extra_credit/    TrafficSliver attack: code, frozen protocol and choices, reference scores, XL split
└── assets/          the chart on this page and make_overview.py, which draws it from the reference results files
```

Raw datasets are not included; each README lists the files to get from the course data and where to put them.
