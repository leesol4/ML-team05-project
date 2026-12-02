"""Train and verify the frozen XL models from the two original XL ZIPs."""

import argparse
from contextlib import contextmanager
import fcntl
from importlib.metadata import version
import math
import os
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd

from experiment_expansion_v3.src.data import build_cache
from experiment_expansion_v3.src.experiment import Cache, save_evaluation
from experiment_expansion_v3.src.metrics import predictions
from experiment_expansion_v3.src.utils import peak_rss_mb
from experiment_improvement.common import load, now, save, sha256
from experiment_improvement.compare import read_saved
from experiment_improvement.feature_cache import FeatureCache, build as build_tabular
from experiment_improvement.model import infer as infer_binary, read_model
from experiment_improvement.screen import worker as train_binary
from experiment_length_adaptive.features import FEATURES, build as build_adaptive
from experiment_length_adaptive.run import CAP_KEYS, PRIMARY, part_inputs, site_requirements, store_part
from experiment_length_adaptive.scoring import acceptance, threshold
from experiment_length_adaptive.training import fit_worker, result_dir
from experiment_sequence.data import build as build_sequence, inputs
from experiment_sequence.run import read_evaluation
from experiment_sequence.training import infer, load_model, run_directory, run_fit


ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "reference"
BASE = ROOT / "experiment_expansion_v3"
BINARY_MODEL = ROOT / "experiment_improvement/runs/XL-final-binary"
ADAPTIVE = ROOT / "experiment_length_adaptive"
SEQ = ROOT / "experiment_sequence"
RUN = SEQ / "runs/XL"
PARTITION = BASE / "data/partitions/XL/partition.csv"
MODELS = {"binary": BINARY_MODEL / "model.txt", "cnn": run_directory("XL", "timing_drop0") / "model.pt",
          **{view: result_dir("XL", view, None) / "model.txt" for view in FEATURES}}
RULES = {"closed": "argmax", "open": PRIMARY, "binary": "fixed_0.5"}
FILES = ("predictions.csv", "probabilities.npz", "metrics.json")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def environment():
    packages = ("lightgbm", "numpy", "pandas", "scikit-learn", "scipy", "joblib", "torch")
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": {name: version(name) for name in packages}}


def reference():
    return load(REFERENCE / "expected.json")


def check_partition():
    require(sha256(PARTITION) == reference()["partition_sha256"], "XL partition SHA-256 differs")


def prepare():
    expected = reference()
    inputs_dir = BASE / "inputs"
    paths = [inputs_dir / name for name in ("mon.zip", "unmon.zip")]
    for path in paths:
        require(path.is_file(), f"Place {path.name} in experiment_expansion_v3/inputs/")
        require(sha256(path) == expected["input_sha256"][path.name], f"Input SHA-256 differs: {path.name}")
    reference_path = REFERENCE / "partition_xl.csv"
    require(sha256(reference_path) == expected["partition_sha256"], "Bundled partition SHA-256 differs")
    marker = BASE / "data/features/XL/cache.json"
    if not marker.is_file():
        # Assign all five fragments of a visit to its recorded split.
        visits = pd.read_csv(reference_path, usecols=["source_trace_id", "partition"]).drop_duplicates()
        require(len(visits) == 38_000 and visits.source_trace_id.is_unique, "Invalid frozen visit assignment")
        assignments = visits.set_index("source_trace_id").partition.to_dict()
        build_cache(*paths, "XL", frozen_assignments=assignments, view_names=("b3", "full"))
    check_partition()
    cache = Cache("XL")
    require(cache.meta["n_samples"] == 190_000 and cache.meta["n_sites"] == 95, "Unexpected XL population")
    for view in ("b3", "full"):
        cache.view(view)
    print("XL archives, 190,000 fragments and 38,000 frozen visits verified.", flush=True)


def train():
    check_partition()
    forms = load(ROOT / "experiment_improvement/records/S_candidate_lock.json")["forms"]
    choices = load(ADAPTIVE / "records/S_selection.json")["candidates"]
    configs = load(SEQ / "records/promotion.json")["XL"]
    build_tabular("XL", {0: True, 10: True})
    train_binary("XL", "binary", forms["binary"], name=BINARY_MODEL.name)
    requirements = site_requirements(choices)
    build_adaptive("XL", tuple(view for view in FEATURES if view in requirements))
    for view, rounds in requirements.items():
        fit_worker("XL", view, rounds=rounds)
    config = configs["closed"]
    require(config == configs["open"] and config["blend"], "Unexpected frozen CNN configuration")
    build_sequence("XL", config["drop"])
    run_fit("XL", config["network"], config["channels"], config["drop"], epochs=config["epochs"])


def evaluate_part(part, cutoffs=None):
    """Score one partition, returning its FPR cutoffs and output file hashes."""
    choices = load(ADAPTIVE / "records/S_selection.json")["candidates"]
    config = load(SEQ / "records/promotion.json")["XL"]["closed"]
    cache = FeatureCache("XL")
    rows, y = cache.base.partition("open", part)
    views = {view: result_dir("XL", view, None) for view in FEATURES}
    prior = part_inputs(cache, rows, "XL", choices, views)
    booster, details = read_model(BINARY_MODEL)
    binary = infer_binary(cache, details["form"], booster, details, rows)
    model, channels = load_model(run_directory("XL", config["network"]))
    cnn = infer(model, inputs("XL", config["drop"]), rows, channels)
    monitored = rows.binary_label.eq(1).to_numpy()
    # Closed95 weights the CNN at 1/2 and each LightGBM view at 1/4.
    closed = (cnn[monitored] + prior["closed"][1]) / 2
    # Open96 weights both site distributions by the same P(MON). The last column is P(UNMON).
    _, _, cnn_joint = acceptance(binary, cnn, "product")
    require(np.array_equal(cnn_joint[:, -1], prior["open"][1][:, -1]), "Inconsistent Binary probabilities")
    opened = (cnn_joint + prior["open"][1]) / 2
    scores = opened[:, :-1].max(axis=1)
    best = opened[:, :-1].argmax(axis=1)
    if part == "validation":
        cutoffs = {name: threshold(y, scores, opened.shape[1] - 1, cap) for name, cap in CAP_KEYS.items()}
    hashes = {
        "closed": store_part(RUN / "closed", part, "closed", (rows[monitored], closed, None, None), cutoffs),
        "open": store_part(RUN / "open", part, "open", (rows, opened, best, scores), cutoffs),
    }
    folder = RUN / "binary"
    folder.mkdir(parents=True, exist_ok=True)
    save_evaluation(folder, part, "binary", rows, rows.binary_label.to_numpy(), binary, details["classes"], {})
    hashes["binary"] = {f"{part}_{name}": sha256(folder / f"{part}_{name}") for name in FILES}
    return cutoffs, hashes


def check_files(hashes):
    for task, files in hashes.items():
        for name, digest in files.items():
            require(sha256(RUN / task / name) == digest, f"Changed output: {task}/{name}")


def evaluate():
    check_partition()
    scoring_files = (
        "reproduce_xl.py",
        "experiment_expansion_v3/src/experiment.py", "experiment_expansion_v3/src/metrics.py",
        "experiment_improvement/feature_cache.py", "experiment_improvement/model.py",
        "experiment_length_adaptive/features.py", "experiment_length_adaptive/run.py",
        "experiment_length_adaptive/scoring.py", "experiment_length_adaptive/training.py",
        "experiment_length_adaptive/records/S_selection.json", "experiment_sequence/data.py",
        "experiment_sequence/training.py", "experiment_sequence/records/promotion.json",
    )
    # Resuming Test requires the same scorer, settings, models, and split used for Validation.
    identity = {"models": {name: sha256(path) for name, path in MODELS.items()},
                "partition_sha256": sha256(PARTITION),
                "scoring_sha256": {name: sha256(ROOT / name) for name in scoring_files}}
    lock = RUN / "validation_lock.json"
    if not lock.exists():
        print("Scoring XL Validation and locking Open thresholds.", flush=True)
        start = time.perf_counter()
        cutoffs, hashes = evaluate_part("validation")
        save(lock, {"identity": identity, "cutoffs": cutoffs, "hashes": hashes, "locked_at": now(),
                    "seconds": time.perf_counter() - start, "peak_rss_mib": peak_rss_mb()})
    frozen = load(lock)
    require(frozen["identity"] == identity, "Models or evaluation code differ from the Validation lock")
    check_files(frozen["hashes"])
    marker = RUN / "test_complete.json"
    if not marker.exists():
        print("Scoring XL Test with frozen Validation thresholds.", flush=True)
        start = time.perf_counter()
        _, hashes = evaluate_part("test", frozen["cutoffs"])
        save(marker, {"lock_sha256": sha256(lock), "hashes": hashes,
                      "seconds": time.perf_counter() - start, "peak_rss_mib": peak_rss_mb()})
    require(load(marker)["lock_sha256"] == sha256(lock), "Test points to another Validation lock")
    check_files(load(marker)["hashes"])


def verify(max_delta_pp):
    check_partition()
    frozen = load(RUN / "validation_lock.json")
    test = load(RUN / "test_complete.json")
    require(test["lock_sha256"] == sha256(RUN / "validation_lock.json"), "Test lock does not match Validation")
    for record in (frozen, test):
        check_files(record["hashes"])
    cache = Cache("XL")
    expected = reference()
    deviations = []
    result = {}
    for task, rule in RULES.items():
        for part in ("validation", "test"):
            if task == "binary":
                rows, _ = cache.partition(task, part)
                p, pred = read_saved(RUN / task, part, task, rows, cache.classes(task))
                require(np.array_equal(pred, predictions(task, p)[rule]), "Binary decisions differ from cutoff 0.5")
            else:
                read_evaluation(cache, "XL", part, task, frozen["cutoffs"])
        metrics = load(RUN / task / "test_metrics.json")[rule]
        if task == "open":
            metrics["site_f1"] = 2 * metrics["c_m"] / (metrics["n_m"] + metrics["d_m"] + metrics["f_u"])
        result[task] = {key: metrics[key] for key in expected["test"][task]}
        for key, archived in expected["test"][task].items():
            value = result[task][key]
            if key == "n":
                require(value == archived, f"Wrong Test row count: {task}")
                continue
            delta = (value - archived) * 100
            deviations.append(abs(delta))
            print(f"{task:6} {key:14} {value:.6f}  reference={archived:.6f}  delta={delta:+.5f} pp")
    cutoff = frozen["cutoffs"][PRIMARY]
    print(f"XL Open cutoff @ 3% Validation FPR: {cutoff:.16g} (reference {expected['cutoff']:.16g})")
    maximum = max(deviations)
    save(RUN / "reproduction_check.json", {"environment": environment(), "cutoff": cutoff,
                                          "largest_test_delta_pp": maximum, "test": result})
    if max_delta_pp is not None:
        require(maximum <= max_delta_pp + 1e-10, f"Largest Test delta is {maximum:.6g} pp")


@contextmanager
def stage_lock():
    for folder in ("experiment_improvement", "experiment_length_adaptive", "experiment_sequence"):
        (ROOT / folder / "records").mkdir(parents=True, exist_ok=True)
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / ".xl.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def main():
    commands = {"prepare": prepare, "train": train, "evaluate": evaluate}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("all", *commands, "verify", "info"))
    parser.add_argument("--max-delta-pp", type=float, help="Fail if Test metric drift exceeds this many percentage points")
    args = parser.parse_args()
    if args.max_delta_pp is not None and (not math.isfinite(args.max_delta_pp) or args.max_delta_pp < 0):
        parser.error("--max-delta-pp must be finite and non-negative")
    if args.stage == "info":
        print(environment())
        return
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), os.environ.get("PYTHONPATH"))))
    with stage_lock():
        stages = commands if args.stage == "all" else (args.stage,)
        for stage in stages:
            if stage in commands:
                print(f"{now()} XL {stage}", flush=True)
                commands[stage]()
        if args.stage in ("all", "verify"):
            verify(args.max_delta_pp)


if __name__ == "__main__":
    main()
