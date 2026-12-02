"""Fit original LightGBM recipes and score fixed candidate inputs."""

import argparse
import time

import lightgbm as lgb
import numpy as np

from experiment_expansion_v3.src.experiment import LABEL_FIELDS, config_for, fit_progress
from experiment_expansion_v3.src.metrics import align_probabilities
from experiment_expansion_v3.src.utils import peak_rss_mb, sha256

from .common import SEED, load, save
from .feature_cache import FeatureCache

FULL = {"binary": "E004", "closed": "E005", "open": "E006"}
BASE = {"drop": 50, "extra": []}


def eligible(rows, task):
    return rows[rows.binary_label.eq(1)] if task == "closed" else rows


def labels(rows, task):
    return rows[LABEL_FIELDS[task]].to_numpy()


def candidate_name(form):
    return f"d{form['drop']}" + "".join(f"_{extra}" for extra in form["extra"])


def model_fit(cache, task, form, rows, run_id):
    training = eligible(rows, task)
    x, names = cache.matrix(form, training)
    recipe = config_for(cache.base, FULL[task])
    estimator = lgb.LGBMClassifier(**recipe["params"])
    started = time.perf_counter()
    estimator.fit(x, labels(training, task), feature_name=names,
                  callbacks=[fit_progress(run_id, task)])
    seconds = time.perf_counter() - started
    classes = estimator.classes_.tolist()
    assert classes == cache.base.classes(task)
    return estimator.booster_, {"classes": classes, "params": recipe["params"], "features": names,
                                "fit_wall_sec": seconds, "training_rows": len(training)}


def infer(cache, form, booster, metadata, rows):
    x, names = cache.matrix(form, rows)
    assert names == metadata["features"]
    raw = booster.predict(x, num_threads=metadata["params"]["n_jobs"])
    if raw.ndim == 1:
        raw = np.column_stack((1 - raw, raw))
    return align_probabilities(raw, metadata["classes"], metadata["classes"]).astype(np.float32)


def folds(cache):
    from sklearn.model_selection import StratifiedKFold, train_test_split

    training = cache.rows[cache.rows.partition.eq("train")]
    visits = training[["source_trace_id", "open_label"]].drop_duplicates()
    assert visits.source_trace_id.is_unique
    by_fold = []
    splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    for fold, (work, hold) in enumerate(splitter.split(visits, visits.open_label)):
        learn, calibrate = train_test_split(work, test_size=.2, random_state=SEED + fold,
                                            stratify=visits.iloc[work].open_label)
        ids = [set(visits.iloc[part].source_trace_id) for part in (learn, calibrate, hold)]
        assert sum(map(len, ids)) == len(set.union(*ids)) == len(visits)
        by_fold.append(tuple(training[training.source_trace_id.isin(groups)] for groups in ids))
    assert sorted(np.concatenate([held.cache_row for _, _, held in by_fold])) == sorted(training.cache_row)
    return by_fold


def save_npz(path, **arrays):
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def read_model(directory):
    facts = load(directory / "fit.json")
    model = directory / "model.txt"
    assert sha256(model) == facts["model_sha256"]
    return lgb.Booster(model_file=str(model)), facts


def work(request_path):
    start = time.perf_counter()
    request = load(request_path)
    task, form = request["task"], request["form"]
    scale = request["scale"]
    destination = request_path.parent
    cache = FeatureCache(scale)
    rows = cache.base.rows
    fold = request.get("fold")
    if fold is None:
        training = rows[rows.partition.eq("train")]
    else:
        training, calibration, held = folds(cache.base)[fold]
    booster, facts = model_fit(cache, task, form, training, request["run_id"])
    if fold is None:
        model_path = destination / "model.txt"
        temporary = model_path.with_suffix(".tmp.txt")
        booster.save_model(temporary)
        temporary.replace(model_path)
        facts["model_sha256"] = sha256(model_path)
        assert lgb.Booster(model_file=str(model_path)).num_feature() == len(facts["features"])
    else:
        # Site-head fold probabilities also cover UNMON for the later open cascade.
        values = {}
        for name, part in (("cal", calibration), ("held", held)):
            values[name] = infer(cache, form, booster, facts, part)
            values[f"{name}_ids"] = part.sample_id.to_numpy(dtype=str)
        path = destination / "probabilities.npz"
        save_npz(path, **values)
        facts["probabilities_sha256"] = sha256(path)
    facts.update(task=task, form=form, scale=scale, fold=fold, request_sha256=sha256(request_path),
                 wall_time_sec=time.perf_counter() - start, peak_rss_mib=peak_rss_mb())
    save(destination / "fit.json", facts)
    print(f"completed {request['run_id']} in {facts['wall_time_sec']:.2f}s "
          f"peak RSS {facts['peak_rss_mib']:.1f} MiB", flush=True)


if __name__ == "__main__":
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("request", type=Path)
    work(parser.parse_args().request)
