#!/usr/bin/env python3
"""Compare SVM and Random Forest models for open-world, low-FPR detection.

The script follows the supplied S0 report: B3 20D features, log1p followed by
StandardScaler, stratified 60/20/20 trace splits, seeds 42/1/7, and a threshold
selected on validation at the requested FPR before measuring the test set.

The report does not specify the exact Closed-margin SVM weighting or the
pAUC-SVM model-selection grid. This implementation makes those choices visible:
the Closed-margin variant weights Unmonitored errors, and the pAUC variant
selects C by validation standardized partial AUC. Change those CLI settings if
the original experiment used different definitions.

Example:
  python low_fpr_svm_rf_experiment.py \
    --input data/b3_s0.csv --label-col label \
    --positive-label Monitored --negative-label Unmonitored \
    --features basic_1 basic_2 basic_3 basic_4 burst_1 burst_2 burst_3 burst_4 burst_5 burst_6 burst_7 burst_8 burst_9 burst_10 timing_1 timing_2 timing_3 timing_4 timing_5 timing_6

Dependencies: numpy, pandas, scikit-learn.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


SEEDS = (42, 1, 7)
DEFAULT_GAMMA = 0.1
DEFAULT_SVM_C = 30.0
DEFAULT_PAUC_C_GRID = (1.0, 3.0, 10.0, 30.0, 100.0)
DEFAULT_CLOSED_NEGATIVE_WEIGHT = 5.0
DEFAULT_TARGET_FPR = 0.10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the S0 low-FPR SVM/RF comparison described in the report."
    )
    parser.add_argument("--input", required=True, type=Path, help="Input CSV with one trace per row.")
    parser.add_argument("--label-col", default="label", help="Binary target column name.")
    parser.add_argument("--positive-label", default="Monitored", help="Value treated as the positive class.")
    parser.add_argument("--negative-label", default="Unmonitored", help="Value treated as the negative class.")
    parser.add_argument(
        "--features",
        nargs=20,
        required=True,
        metavar="FEATURE",
        help="Exactly the 20 B3 feature column names, in any order.",
    )
    parser.add_argument("--target-fpr", type=float, default=DEFAULT_TARGET_FPR)
    parser.add_argument("--gamma", type=float, default=DEFAULT_GAMMA)
    parser.add_argument("--svm-c", type=float, default=DEFAULT_SVM_C, help="Baseline SVM C; report context indicates C=30 for S0.")
    parser.add_argument(
        "--closed-negative-weight",
        type=float,
        default=DEFAULT_CLOSED_NEGATIVE_WEIGHT,
        help="Class weight for Unmonitored in the Closed-margin SVM proxy.",
    )
    parser.add_argument(
        "--pauc-c-grid",
        nargs="+",
        type=float,
        default=list(DEFAULT_PAUC_C_GRID),
        help="C values evaluated by validation pAUC for the pAUC-based SVM.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "low_fpr_results",
        help="Folder for per-seed and summary CSV files.",
    )
    parser.add_argument("--csv-sep", default=",", help="CSV delimiter (default: comma).")
    return parser.parse_args()


def prepare_data(
    frame: pd.DataFrame,
    feature_columns: list[str],
    label_column: str,
    positive_label: str,
    negative_label: str,
) -> tuple[np.ndarray, np.ndarray]:
    if len(feature_columns) != 20 or len(set(feature_columns)) != 20:
        raise ValueError("Pass exactly 20 distinct B3 feature columns.")

    required = feature_columns + [label_column]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Columns missing from input CSV: {missing}")

    labels = frame[label_column].astype(str).str.strip()
    observed = set(labels.dropna().unique())
    expected = {positive_label, negative_label}
    if observed != expected:
        raise ValueError(
            f"Expected only labels {sorted(expected)}, found {sorted(observed)}. "
            "Use --positive-label and --negative-label to match the CSV."
        )

    features = frame[feature_columns].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64)
    if not np.isfinite(features).all():
        raise ValueError("B3 feature columns contain missing or non-finite values; resolve them before training.")
    if (features < 0).any():
        raise ValueError("log1p requires nonnegative B3 features; inspect the selected feature columns.")

    # The report applies log1p and StandardScaler to all models for a common input.
    features = np.log1p(features)
    targets = (labels == positive_label).to_numpy(dtype=np.int8)
    return features, targets


def split_and_scale(
    features: np.ndarray,
    targets: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_train, x_holdout, y_train, y_holdout = train_test_split(
        features,
        targets,
        test_size=0.40,
        stratify=targets,
        random_state=seed,
    )
    x_validation, x_test, y_validation, y_test = train_test_split(
        x_holdout,
        y_holdout,
        test_size=0.50,
        stratify=y_holdout,
        random_state=seed,
    )

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_validation = scaler.transform(x_validation)
    x_test = scaler.transform(x_test)
    return x_train, y_train, x_validation, y_validation, x_test, y_test


def validation_threshold(y_validation: np.ndarray, scores: np.ndarray, target_fpr: float) -> float:
    """Choose the threshold with highest validation TPR while FPR stays at target or below."""
    fpr, tpr, thresholds = roc_curve(y_validation, scores, pos_label=1, drop_intermediate=False)
    eligible = np.flatnonzero(fpr <= target_fpr + 1e-12)
    if eligible.size == 0:
        raise RuntimeError("Could not find a validation threshold at the requested FPR.")
    best = eligible[np.argmax(tpr[eligible])]
    return float(thresholds[best])


def binary_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    target_fpr: float,
) -> dict[str, float]:
    predictions = (scores >= threshold).astype(np.int8)
    positives = y_true == 1
    negatives = y_true == 0
    tpr = float(np.mean(predictions[positives] == 1))
    fpr = float(np.mean(predictions[negatives] == 1))
    return {
        "tpr_at_target_fpr": tpr,
        "test_fpr": fpr,
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pauc": float(roc_auc_score(y_true, scores, max_fpr=target_fpr)),
        "threshold": threshold,
    }


def pauc_score(y_true: np.ndarray, scores: np.ndarray, target_fpr: float) -> float:
    return float(roc_auc_score(y_true, scores, max_fpr=target_fpr))


def fit_svm(
    x_train: np.ndarray,
    y_train: np.ndarray,
    c_value: float,
    gamma: float,
    *,
    class_weight: dict[int, float] | None = None,
    probability: bool = False,
    seed: int = 42,
) -> SVC:
    model = SVC(
        C=c_value,
        kernel="rbf",
        gamma=gamma,
        class_weight=class_weight,
        probability=probability,
        random_state=seed,
    )
    model.fit(x_train, y_train)
    return model


def run_experiment(args: argparse.Namespace) -> pd.DataFrame:
    frame = pd.read_csv(args.input, sep=args.csv_sep)
    features, targets = prepare_data(
        frame,
        list(args.features),
        args.label_col,
        args.positive_label,
        args.negative_label,
    )

    if not 0.0 < args.target_fpr < 1.0:
        raise ValueError("--target-fpr must be between 0 and 1.")
    if args.svm_c <= 0 or args.gamma <= 0 or args.closed_negative_weight <= 0:
        raise ValueError("C, gamma, and class weights must be positive.")
    if not args.pauc_c_grid or any(value <= 0 for value in args.pauc_c_grid):
        raise ValueError("--pauc-c-grid must contain positive C values.")

    rows: list[dict[str, Any]] = []
    for seed in SEEDS:
        x_train, y_train, x_validation, y_validation, x_test, y_test = split_and_scale(features, targets, seed)

        # Baseline configuration: RBF SVM with the S0 C=30, gamma=0.1 setting.
        baseline_svm = fit_svm(
            x_train, y_train, args.svm_c, args.gamma, probability=True, seed=seed
        )
        baseline_val = baseline_svm.decision_function(x_validation)
        baseline_test = baseline_svm.decision_function(x_test)

        # Explicit proxy for the report's Closed-margin SVM: penalize errors on
        # Unmonitored traces more heavily. Update the weight if the original
        # experiment used a different margin or loss definition.
        closed_svm = fit_svm(
            x_train,
            y_train,
            args.svm_c,
            args.gamma,
            class_weight={0: args.closed_negative_weight, 1: 1.0},
            seed=seed,
        )
        closed_val = closed_svm.decision_function(x_validation)
        closed_test = closed_svm.decision_function(x_test)

        # Select C on validation pAUC, keeping the report's gamma fixed.
        best_pauc_model: SVC | None = None
        best_pauc_value = -np.inf
        best_pauc_c: float | None = None
        best_pauc_val: np.ndarray | None = None
        for c_value in args.pauc_c_grid:
            candidate = fit_svm(x_train, y_train, c_value, args.gamma, seed=seed)
            candidate_val = candidate.decision_function(x_validation)
            candidate_pauc = pauc_score(y_validation, candidate_val, args.target_fpr)
            if candidate_pauc > best_pauc_value:
                best_pauc_model = candidate
                best_pauc_value = candidate_pauc
                best_pauc_c = float(c_value)
                best_pauc_val = candidate_val
        assert best_pauc_model is not None and best_pauc_val is not None and best_pauc_c is not None
        pauc_test = best_pauc_model.decision_function(x_test)

        # The report says RF was compared without a separate hyperparameter search.
        # All sklearn defaults are retained except seed and parallel execution.
        random_forest = RandomForestClassifier(random_state=seed, n_jobs=-1)
        random_forest.fit(x_train, y_train)
        rf_val = random_forest.predict_proba(x_validation)[:, 1]
        rf_test = random_forest.predict_proba(x_test)[:, 1]

        ensemble_val = 0.5 * baseline_svm.predict_proba(x_validation)[:, 1] + 0.5 * rf_val
        ensemble_test = 0.5 * baseline_svm.predict_proba(x_test)[:, 1] + 0.5 * rf_test

        model_scores = {
            "Basic SVM": (baseline_val, baseline_test, args.svm_c),
            "Closed-margin SVM (weighted proxy)": (closed_val, closed_test, args.svm_c),
            "pAUC-based SVM": (best_pauc_val, pauc_test, best_pauc_c),
            "Random Forest": (rf_val, rf_test, np.nan),
            "SVM + RF ensemble": (ensemble_val, ensemble_test, args.svm_c),
        }

        for model_name, (validation_scores, test_scores, selected_c) in model_scores.items():
            threshold = validation_threshold(y_validation, validation_scores, args.target_fpr)
            metrics = binary_metrics(y_test, test_scores, threshold, args.target_fpr)
            rows.append(
                {
                    "seed": seed,
                    "model": model_name,
                    "selected_c": selected_c,
                    **metrics,
                }
            )

    return pd.DataFrame(rows)


def summarize(per_seed: pd.DataFrame) -> pd.DataFrame:
    metric_columns = ["tpr_at_target_fpr", "test_fpr", "roc_auc", "pauc"]
    grouped = per_seed.groupby("model", sort=False)[metric_columns]
    means = grouped.mean().add_suffix("_mean")
    stds = grouped.std(ddof=1).fillna(0.0).add_suffix("_std")
    return means.join(stds).reset_index()


def main() -> None:
    args = parse_args()
    per_seed = run_experiment(args)
    summary = summarize(per_seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_seed_path = args.output_dir / "low_fpr_per_seed.csv"
    summary_path = args.output_dir / "low_fpr_summary.csv"
    per_seed.to_csv(per_seed_path, index=False)
    summary.to_csv(summary_path, index=False)

    print(f"S0 low-FPR comparison at target FPR={args.target_fpr:.1%}")
    print("Mean ± sample SD across seeds 42, 1, 7")
    for row in summary.itertuples(index=False):
        print(
            f"{row.model}: "
            f"TPR={row.tpr_at_target_fpr_mean:.2%} ± {row.tpr_at_target_fpr_std:.2%}, "
            f"Test FPR={row.test_fpr_mean:.2%} ± {row.test_fpr_std:.2%}, "
            f"ROC-AUC={row.roc_auc_mean:.3f} ± {row.roc_auc_std:.3f}, "
            f"pAUC@{args.target_fpr:.0%}={row.pauc_mean:.3f} ± {row.pauc_std:.3f}"
        )
    print(f"Per-seed results: {per_seed_path}")
    print(f"Summary: {summary_path}")
    print(
        "Note: Closed-margin SVM is implemented as an Unmonitored-weighted proxy; "
        "the supplied report did not specify its exact weighting."
    )


if __name__ == "__main__":
    main()
