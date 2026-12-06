"""RBF-SVM tuning on B3 features, Closed95 (slide 4: "90 configurations of transforms, C and gamma").

Rewritten for this repository: the original tuning code was not available, so the
grid below is our own and is fixed before any run. It has 3 transforms x 6 C x
5 gamma = 90 configurations.

Protocol, the same as the other scripts in this folder:
  1. Fit each configuration on Train only and score it on Validation.
  2. Choose the configuration with the highest Validation accuracy (ties: higher
     Macro-F1, then earlier in the grid). Write the choice to frozen_selection.json
     before any Test prediction.
  3. Refit the chosen configuration and the data team's baseline (StandardScaler,
     C=10, gamma='scale') on Train, and score both once on Test.

Python 3.12+; numpy, pandas, scikit-learn, threadpoolctl.
Usage: python run_svm_tuning.py [--protocols S1 S0] [--jobs 8]
Defaults: --data-dir main_project/data, --out main_project/results/model_candidates/svm_tuning
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, QuantileTransformer, StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from run_rf_knn import load_and_validate

SEED = 20261022
TRANSFORMS = ("standard", "log1p_standard", "quantile_normal")
C_VALUES = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
GAMMAS = ("scale", 0.01, 0.03, 0.1, 0.3)
GRID = [{"transform": t, "C": c, "gamma": g} for t, c, g in itertools.product(TRANSFORMS, C_VALUES, GAMMAS)]
BASELINE = {"transform": "standard", "C": 10.0, "gamma": "scale"}  # data team's setting in experiment_results.csv
assert len(GRID) == 90 and BASELINE in GRID


def make_model(params: dict) -> object:
    if params["transform"] == "standard":
        steps = [StandardScaler()]
    elif params["transform"] == "log1p_standard":
        steps = [FunctionTransformer(np.log1p, validate=False), StandardScaler()]
    else:
        steps = [QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=SEED)]
    return make_pipeline(*steps, SVC(kernel="rbf", C=params["C"], gamma=params["gamma"],
                                     cache_size=1000, random_state=SEED))


def fit_and_score(params: dict, x_fit, y_fit, x_eval, y_eval) -> dict:
    with threadpool_limits(1):
        t0 = time.perf_counter()
        model = make_model(params).fit(x_fit, y_fit)
        fit_seconds = time.perf_counter() - t0
        pred = model.predict(x_eval)
    return {**params, "accuracy": float(accuracy_score(y_eval, pred)),
            "macro_f1": float(f1_score(y_eval, pred, average="macro")), "fit_seconds": fit_seconds}


def main() -> None:
    root = Path(__file__).resolve().parent.parent  # main_project/
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(root / "data"))
    ap.add_argument("--out", default=str(root / "results" / "model_candidates" / "svm_tuning"))
    ap.add_argument("--protocols", nargs="+", choices=("S0", "S1"), default=["S1"])
    ap.add_argument("--jobs", type=int, default=8, help="configurations fitted in parallel (1 thread each)")
    args = ap.parse_args()
    data, out = Path(args.data_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    X, meta, splits = load_and_validate(data)
    y_all = meta.label96.to_numpy()
    monitored = y_all < 95
    print("START", time.strftime("%Y-%m-%d %H:%M:%S"), "configurations", len(GRID), flush=True)

    search, frozen = [], {}
    for protocol in args.protocols:
        ids = {p: np.flatnonzero(monitored & (splits[protocol] == p)) for p in ("train", "validation", "test")}
        rows = Parallel(n_jobs=args.jobs)(
            delayed(fit_and_score)(params, X[ids["train"]], y_all[ids["train"]],
                                   X[ids["validation"]], y_all[ids["validation"]]) for params in GRID)
        for j, row in enumerate(rows):
            search.append({"protocol": protocol, "candidate": j, **row})
        best = max(range(len(rows)), key=lambda j: (rows[j]["accuracy"], rows[j]["macro_f1"], -j))
        base = GRID.index(BASELINE)
        frozen[protocol] = {"selected": GRID[best], "selected_validation": rows[best],
                            "baseline": BASELINE, "baseline_validation": rows[base]}
        print(f"{protocol} Validation accuracy: baseline {rows[base]['accuracy']:.2%} -> "
              f"selected {rows[best]['accuracy']:.2%} {GRID[best]}", flush=True)

    pd.DataFrame(search).to_csv(out / "candidate_search.csv", index=False)
    (out / "frozen_selection.json").write_text(json.dumps(frozen, indent=2))
    print("FROZEN", {p: v["selected"] for p, v in frozen.items()}, flush=True)

    results = []
    for protocol in args.protocols:
        ids = {p: np.flatnonzero(monitored & (splits[protocol] == p)) for p in ("train", "test")}
        for role in ("baseline", "selected"):
            params = frozen[protocol][role]
            row = fit_and_score(params, X[ids["train"]], y_all[ids["train"]], X[ids["test"]], y_all[ids["test"]])
            results.append({"protocol": protocol, "role": role,
                            "validation_accuracy": frozen[protocol][f"{role}_validation"]["accuracy"],
                            "test_accuracy": row["accuracy"], "test_macro_f1": row["macro_f1"], **params})
            print(f"{protocol} {role:8s} Test accuracy {row['accuracy']:.2%}  Macro-F1 {row['macro_f1']:.4f}  {params}",
                  flush=True)
    pd.DataFrame(results).to_csv(out / "test_results.csv", index=False)

    env = {"python": platform.python_version(), "platform": platform.platform(), "sklearn": sklearn.__version__,
           "numpy": np.__version__, "pandas": pd.__version__, "seed": SEED,
           "dataset_file_sha256": {f: hashlib.sha256((data / f).read_bytes()).hexdigest()
                                   for f in ("feature_matrix.npz", "trace_metadata.csv", "split_manifest.csv")}}
    (out / "environment_and_hashes.json").write_text(json.dumps(env, indent=2))
    print("DONE", out, flush=True)


if __name__ == "__main__":
    main()
