"""Load aligned XL feature rows and use the recorded LightGBM settings."""

import json

import numpy as np
import pandas as pd

from .features import NAMES, VIEWS
from .metrics import evaluate, predictions
from .utils import ROOT, now, peak_rss_mb, save_json, sha256


CONFIG = ROOT / "configs/s_experiments.json"
LABEL_FIELDS = {"binary": "binary_label", "closed": "open_label", "open": "open_label"}
DEFAULT_SETTINGS = json.loads(CONFIG.read_text())


class Cache:
    def __init__(self, dataset, root=ROOT):
        self.dataset = dataset
        self.directory = root / "data/features" / dataset
        self.meta = json.loads((self.directory / "cache.json").read_text())
        partition = root / "data/partitions" / dataset / "partition.csv"
        manifest = root / "data/manifests" / dataset / "manifest.csv"
        ids = self.directory / "sample_ids.npy"
        assert sha256(partition) == self.meta["partition_hash"]
        assert sha256(manifest) == self.meta["manifest_hash"]
        assert sha256(ids) == self.meta["sample_ids_hash"]
        self.rows = pd.read_csv(partition)
        assert np.array_equal(self.rows.cache_row.to_numpy(), np.arange(self.meta["n_samples"]))
        assert np.array_equal(self.rows.sample_id.to_numpy(), np.load(ids))
        assert self.rows.sample_id.is_unique
        assert self.rows.groupby("source_trace_id").partition.nunique().eq(1).all()
        assert self.rows.groupby("source_trace_id").size().eq(5).all()
        self.label_mapping = json.loads((manifest.parent / "class_mapping.json").read_text())

    def partition(self, task, part, pilot=False):
        rows = self.rows[self.rows.partition.eq(part)]
        if task == "closed":
            rows = rows[rows.binary_label.eq(1)]
        if pilot:
            groups = rows.groupby("binary_label").source_trace_id.unique()
            rows = rows[rows.source_trace_id.isin(np.concatenate([g[:20] for g in groups]))]
        labels = rows[LABEL_FIELDS[task]].to_numpy()
        assert set(labels) == set(self.classes(task))
        return rows, labels

    def classes(self, task):
        return list(map(int, self.label_mapping[task]))

    def view(self, view):
        settings = self.meta["views"][view]
        assert settings["names"] == NAMES[view]
        path = self.directory / f"{view}.npy"
        assert settings["sha256"] == sha256(path)
        matrix = np.load(path, mmap_mode="r", allow_pickle=False)
        assert matrix.dtype == np.float32 and matrix.shape == (self.meta["n_samples"], len(NAMES[view]))
        return matrix


def config_for(cache, run_id, pilot=False, settings=DEFAULT_SETTINGS):
    if pilot:
        task, method = "binary", "b3"
    else:
        run_ids = {name: (task, method) for name, task, method in settings["runs"]}
        task, method = run_ids[run_id]
    recipe = settings["task_settings"][task]
    params = {**settings["base_params"], "random_state": settings["seed"], "n_jobs": settings["n_jobs"],
              "n_estimators": 10 if pilot else recipe["rounds"][method], "num_leaves": recipe["num_leaves"],
              "min_child_samples": recipe["min_child_samples"]}
    classes = cache.classes(task)
    if method != "b3":
        params.update(recipe["extended"])
        if task == "open":
            unmon = next(int(label) for label, name in cache.label_mapping[task].items() if name == "UNMON")
            assert unmon == classes[-1]
            params["class_weight"] = {label: (.5 if label == unmon else 1.) for label in classes}
    views = list(VIEWS) if method == "mv10" else [method]
    assert all(view in cache.meta["views"] for view in views)
    return {"run_id": run_id, "dataset": cache.dataset, "pilot": pilot, "task": task, "method": method,
            "params": params, "views": views, "classes": classes, "class_mapping": cache.label_mapping[task],
            "split_id": settings["split_id"], "train_scope": "train", "cache_key": cache.meta["cache_key"],
            "manifest_hash": cache.meta["manifest_hash"], "partition_hash": cache.meta["partition_hash"],
            "probabilities_dtype": "float32",
            "threshold_policy": {"binary": "p(MON)>=0.5", "closed": "argmax",
                                 "open": "argmax and strict > validation cap 1/2/3/5%"}[task]}


def save_evaluation(directory, part, task, rows, y, p, classes, thresholds):
    outputs = predictions(task, p, thresholds)
    y = np.asarray(y)
    scores = {name: evaluate(task, y, pred, p) for name, pred in outputs.items()}
    if task == "binary":
        confidence = p[:, 1]
    elif task == "open":
        confidence = p[:, :-1].max(1)
    else:
        confidence = p.max(1)
    table = pd.DataFrame({"sample_id": rows.sample_id.to_numpy(), "source_trace_id": rows.source_trace_id.to_numpy(),
                          "true_label": y, "score": confidence, **{f"pred_{n}": pred for n, pred in outputs.items()}})
    assert table.sample_id.is_unique
    table.to_csv(directory / f"{part}_predictions.csv", index=False)
    np.savez_compressed(directory / f"{part}_probabilities.npz", sample_ids=table.sample_id.to_numpy(dtype=str),
                        classes=np.asarray(classes), probabilities=p)
    save_json(directory / f"{part}_metrics.json", scores)
    return scores


def fit_progress(run_id, view):
    def report(env):
        completed = env.iteration - env.begin_iteration + 1
        if completed == 1 or completed % 100 == 0:
            total = env.end_iteration - env.begin_iteration
            print(f"{now()} {run_id} {view} round={completed}/{total} RSS={peak_rss_mb():.1f} MiB",
                  flush=True)
    return report
