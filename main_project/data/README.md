# Input data (not in the repository)

Set the location with the `WF_DATA` environment variable (default: this folder). On the lab server, set it in `server/env.sh`.

| File | Required | Contents |
|---|---|---|
| `feature_matrix.npz` | Yes | 29,000 traces × 20 B3 features, in `trace_id` order |
| `trace_metadata.csv` | Yes | trace_id, source (mon/unmon), url_id, repeat_id, label96, label_binary, raw_sha256 |
| `split_manifest.csv` | Yes | train / validation / test assignment for each protocol (S0, S1), seed 20261022 |
| `mon_standard.pkl` + `unmon_standard10.pkl` | One of the two | Raw traces as the original PKL files |
| `raw_linked.npz` | One of the two | Raw traces in metadata order (about 970 MB) |
| `clean_features.npz` | Recommended | The 347 features from the team notebook (full and nosize views). If missing, `n01_team_features.py` recomputes them with the same formulas |

The quick evaluation (`run.sh --bundle`, README 5.2) needs only the three required files. The raw traces and `clean_features.npz` are used only for full retraining (README 5.3).

You can also point `WF_DATA` at the original 1122 layout (`02_Data_and_Features/Precomputed_29k_B3/`).
