# Input data

The code reads its input data from this folder. To use another folder, set `WF_DATA` in `server/env.sh` (README 5.4 Step 2).

## Included in the repository

These three files were derived by our team from the course dataset. They are small (about 10 MB) and are required to reproduce the results, so they are part of the repository.

| File | Contents |
|---|---|
| `split_manifest.csv` | Train / Validation / Test assignment for each protocol (S0, S1), seed 20261022. No code in this repository can regenerate it |
| `trace_metadata.csv` | trace_id, source (mon/unmon), url_id, repeat_id, label96, label_binary, raw_sha256 |
| `feature_matrix.npz` | 29,000 traces × 20 B3 features, in `trace_id` order |

These are enough for the quick evaluation (`run.sh --bundle`, README 5.3) and for the split checks.

A fourth file, `experiment_results.csv` (16 KB), holds the data team's baseline results on B3 features (LR, decision tree, SVM; S0 and S1). It is only used by the model comparison in `model_candidates/`.

## Not included: add for full retraining

The raw traces come from the course dataset (Google Drive folder `Machine Learning Dataset`) and are not redistributed here. Full retraining (README 5.4) needs these two files in this folder:

| File | Size (bytes) | SHA-256 |
|---|---|---|
| `mon_standard.pkl` | 716,586,183 | `bc7dd99fe3e13cdedb504251a3b43be52776ee51cda2ea91ba7dc1e80d4fd18e` |
| `unmon_standard10.pkl` | 428,241,769 | `e763814fe22dfa6264b5106fe1b7d43b68df694767cd09623edbe300505671ce` |

Check them with `shasum -a 256 *.pkl` (Linux: `sha256sum *.pkl`). The same folder also has `unmon_standard10_3000.pkl` and `load_pickle_code.ipynb`, which are not needed.

Instead of the two PKL files, `raw_linked.npz` (the same traces in metadata order, about 970 MB) also works.

Optional: `clean_features.npz`, the 347 features from the team notebook (full and nosize views). If it is missing, `n01_team_features.py` recomputes them from the raw traces with the same formulas; small floating-point differences from the notebook's file are possible.

You can also point `WF_DATA` at the original 1122 layout (`02_Data_and_Features/Precomputed_29k_B3/`).
