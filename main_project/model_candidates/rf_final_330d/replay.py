"""Replay the frozen S1 Closed95, Binary, and Open96 330D Random Forest models.

Feature arrays are packaged separately. This scorer does no feature extraction,
split generation, feature selection, threshold tuning, or Test-driven selection.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score


ROOT = Path(__file__).resolve().parent
SEEDS = (20261022, 20261023, 20261024)
EXPECTED_HASHES = {
    "record_manifest.csv": "2b5d6b02ddb9bab48f1eacdf375fbf036313dd46e0b9b20164bc95b94ff95389",
    "train_validation_features.npz": "3b5b6e5bbe6680145c3c07a0dd3c03e38534cf29c2795bb4bcb8ffde0bdf2767",
    "test_features.npz": "2203b711f3210bb5f67a18d8afaf48801059523faeaaac7edb0fe186b9785c88",
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load() -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    if sklearn.__version__ != "1.6.1":
        raise RuntimeError(f"Expected scikit-learn 1.6.1, found {sklearn.__version__}")
    for name, expected in EXPECTED_HASHES.items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Feature file hash mismatch: {name}")
    records = pd.read_csv(ROOT / "record_manifest.csv")
    if len(records) != 29000 or not np.array_equal(records.dataset_row.to_numpy(), np.arange(29000)):
        raise ValueError("Record manifest is not the 29,000-row original order")
    if not records.trace_id.is_unique:
        raise ValueError("Duplicate trace IDs")
    with np.load(ROOT / "train_validation_features.npz", allow_pickle=False) as z:
        work_rows = z["rows"].copy()
        train_rows = z["train_rows"].copy()
        validation_rows = z["validation_rows"].copy()
        augmented_rows = z["augmented_train_rows"].copy()
        work_x = z["X330"].copy()
        augmented_x = z["X330_augmented_train"].copy()
    with np.load(ROOT / "test_features.npz", allow_pickle=False) as z:
        test_rows = z["rows"].copy()
        test_x = z["X330"].copy()
    expected_rows = {part: np.flatnonzero(records.s1_split.eq(part).to_numpy())
                     for part in ("train", "validation", "test")}
    for name, rows in (("train", train_rows), ("validation", validation_rows), ("test", test_rows)):
        np.testing.assert_array_equal(rows, expected_rows[name])
    np.testing.assert_array_equal(augmented_rows, train_rows)
    np.testing.assert_array_equal(work_rows, np.sort(np.r_[train_rows, validation_rows]))
    if work_x.shape != (23200, 330) or augmented_x.shape != (17400, 330) or test_x.shape != (5800, 330):
        raise ValueError("Unexpected feature dimensions")
    if not all(np.isfinite(x).all() for x in (work_x, augmented_x, test_x)):
        raise ValueError("Nonfinite features")
    train_mon = train_rows[train_rows < 19000]
    test_mon = test_rows[test_rows < 19000]
    if np.intersect1d(records.url_id.iloc[train_mon], records.url_id.iloc[test_mon]).size:
        raise ValueError("Monitored Train/Test URL_ID leakage")
    return records, {"work_rows": work_rows, "train_rows": train_rows,
                     "validation_rows": validation_rows, "test_rows": test_rows,
                     "work_x": work_x, "augmented_x": augmented_x, "test_x": test_x}


def evaluate(task: str, truth: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    result = {"accuracy": float(accuracy_score(truth, pred))}
    if task == "closed95":
        result["macro_f1"] = float(f1_score(truth, pred, labels=np.arange(95), average="macro", zero_division=0))
    elif task == "binary":
        mon, unmon = truth == 1, truth == 0
        result.update(macro_f1=float(f1_score(truth, pred, labels=[0, 1], average="macro", zero_division=0)),
                      monitored_f1=float(f1_score(truth, pred, pos_label=1, zero_division=0)),
                      tpr=float((pred[mon] == 1).mean()), fpr=float((pred[unmon] == 1).mean()),
                      precision=float(precision_score(truth, pred, pos_label=1, zero_division=0)))
    else:
        mon, unmon = truth != 95, truth == 95
        predicted_mon = pred != 95
        result.update(macro_f1=float(f1_score(truth, pred, labels=np.arange(96), average="macro", zero_division=0)),
                      exact_site_tpr=float((pred[mon] == truth[mon]).mean()),
                      monitored_detection_tpr=float((pred[mon] != 95).mean()),
                      fpr=float((pred[unmon] != 95).mean()),
                      precision=float((pred[mon] == truth[mon]).sum() / predicted_mon.sum()) if predicted_mon.sum() else 0.0)
    return result


def run(task: str, seed: int, records: pd.DataFrame, data: dict[str, np.ndarray], output: Path | None) -> dict:
    tr, te = data["train_rows"], data["test_rows"]
    if task == "closed95":
        tr, te = tr[tr < 19000], te[te < 19000]
    work_pos = np.full(len(records), -1, dtype=np.int32)
    work_pos[data["work_rows"]] = np.arange(len(data["work_rows"]))
    aug_pos = np.full(len(records), -1, dtype=np.int32)
    aug_pos[data["train_rows"]] = np.arange(len(data["train_rows"]))
    test_pos = np.full(len(records), -1, dtype=np.int32)
    test_pos[data["test_rows"]] = np.arange(len(data["test_rows"]))
    fit_x = np.vstack((data["work_x"][work_pos[tr]], data["augmented_x"][aug_pos[tr]]))
    test_x = data["test_x"][test_pos[te]]
    y96 = records.label96.to_numpy(int)
    y = records.label_binary.to_numpy(int) if task == "binary" else y96
    weights = None if task == "closed95" else (
        {0: 0.5, 1: 1.0} if task == "binary" else {i: (0.5 if i == 95 else 1.0) for i in range(96)})
    model = RandomForestClassifier(n_estimators=800, criterion="gini", max_features=16,
                                   min_samples_leaf=1, bootstrap=True, class_weight=weights,
                                   random_state=seed, n_jobs=4)
    model.fit(fit_x, np.r_[y[tr], y[tr]])
    pred = model.predict(test_x)
    result = {"task": task, "seed": seed, "train_original_n": len(tr),
              "train_augmented_n": len(tr), "test_n": len(te), **evaluate(task, y[te], pred)}
    if output is not None:
        prediction = pd.DataFrame({"dataset_row": te, "trace_id": records.trace_id.iloc[te].to_numpy(),
                                   "truth": y[te], "prediction": pred})
        prediction.to_csv(output / f"{task}_seed{seed}_predictions.csv", index=False)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=("closed95", "binary", "open96", "all"), default="all")
    parser.add_argument("--seed", type=int, choices=SEEDS, help="One seed; omitted means all three")
    parser.add_argument("--dry-run", action="store_true", help="Verify inputs and splits without fitting")
    parser.add_argument("--output-dir", type=Path, help="New directory for metrics/predictions")
    args = parser.parse_args()
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=False)
    records, data = load()
    print("VERIFIED", {"records": len(records), "train": len(data["train_rows"]),
                       "validation": len(data["validation_rows"]), "test": len(data["test_rows"]),
                       "features": 330, "sklearn": sklearn.__version__}, flush=True)
    if args.dry_run:
        return
    tasks = ("closed95", "binary", "open96") if args.task == "all" else (args.task,)
    seeds = (args.seed,) if args.seed is not None else SEEDS
    results = []
    for task in tasks:
        for seed in seeds:
            result = run(task, seed, records, data, args.output_dir)
            results.append(result)
            print("RESULT", result, flush=True)
            if args.output_dir is not None:
                pd.DataFrame(results).to_csv(args.output_dir / "metrics.csv", index=False)
    print("MEAN", pd.DataFrame(results).groupby("task").mean(numeric_only=True).to_json(orient="index"), flush=True)


if __name__ == "__main__":
    main()
