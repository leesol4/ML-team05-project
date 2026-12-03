# Input data

The location is set with the `WF_DATA` environment variable (default: this folder). On the lab server, set it in `server/env.sh`.

## Included in the repository

These three files were derived by our team from the course dataset. They are small (about 10 MB) and are required to reproduce the results, so they are part of the repository.

| File | Contents |
|---|---|
| `split_manifest.csv` | Train / Validation / Test assignment for each protocol (S0, S1), seed 20261022. No code in this repository can regenerate it |
| `trace_metadata.csv` | trace_id, source (mon/unmon), url_id, repeat_id, label96, label_binary, raw_sha256 |
| `feature_matrix.npz` | 29,000 traces × 20 B3 features, in `trace_id` order |

These are enough for the quick evaluation (`run.sh --bundle`, README 5.2) and for the split checks.

## Not included: add for full retraining

The raw traces come from the course dataset and are not redistributed here. Full retraining (README 5.3) needs one of the following in this folder:

| File | Contents |
|---|---|
| `mon_standard.pkl` + `unmon_standard10.pkl` | Raw traces as provided with the course dataset (about 1.1 GB) |
| `raw_linked.npz` | The same raw traces in metadata order (about 970 MB) |

Optional: `clean_features.npz`, the 347 features from the team notebook (full and nosize views). If it is missing, `n01_team_features.py` recomputes them from the raw traces with the same formulas; small floating-point differences from the notebook's file are possible.

You can also point `WF_DATA` at the original 1122 layout (`02_Data_and_Features/Precomputed_29k_B3/`).
