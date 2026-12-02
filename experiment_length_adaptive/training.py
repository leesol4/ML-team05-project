"""Train and checkpoint the two new LightGBM feature views."""

import argparse
from pathlib import Path
import subprocess
import sys
import time

import lightgbm as lgb
import numpy as np

from experiment_expansion_v3.src.experiment import config_for, fit_progress
from experiment_expansion_v3.src.metrics import align_probabilities
from experiment_expansion_v3.src.utils import peak_rss_mb
from experiment_improvement.feature_cache import FeatureCache
from experiment_improvement.model import eligible, folds, labels, save_npz

from .common import PRIOR, ROOT, load, log, record, save, sha256, verify_hashes
from .features import design

FULL, HALF = 651, 325


def result_dir(scale, name, fold):
    period = f"fold{fold}" if fold is not None else "final"
    return ROOT / "runs" / f"{scale}-{name}-{period}"


def fit_worker(scale, name, fold=None, rounds=FULL):
    directory = result_dir(scale, name, fold)
    directory.mkdir(parents=True, exist_ok=True)
    fit, request = directory / "fit.json", directory / "config.json"
    settings_path = ROOT.parent / "experiment_expansion_v3/configs/s_experiments.json"
    config = {"scale": scale, "name": name, "fold": fold, "rounds": rounds,
              "cache_sha256": sha256(ROOT / "data" / scale / "cache.json"),
              "settings_sha256": sha256(settings_path),
              "previous_candidate_sha256": sha256(PRIOR / "records/S_candidate_lock.json"),
              "code_sha256": {filename: sha256(ROOT / filename) for filename in ("training.py", "features.py")}}
    if request.exists():
        assert load(request) == config
    else:
        save(request, config)
    if fit.exists():
        facts = load(fit)
        assert facts["config_sha256"] == sha256(request)
        verify_hashes(directory, facts["hashes"])
        return directory
    attempt = directory / f"attempt_{len(list(directory.glob('attempt_*.log'))) + 1:02}.log"
    command = [sys.executable, "-B", "-u", "-m", "experiment_length_adaptive.training", str(request)]
    record(directory.name, "RUNNING", command=command, log=str(attempt.relative_to(ROOT)), config=config)
    print(f"starting {directory.name}", flush=True)
    start = time.perf_counter()
    with attempt.open("w") as stream:
        result = subprocess.run(command, cwd=ROOT.parent, stdout=stream, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        record(directory.name, "FAILED", exit_code=result.returncode, seconds=time.perf_counter() - start,
               log=str(attempt.relative_to(ROOT)))
        raise RuntimeError(f"{directory.name} exited {result.returncode}. See {attempt}")
    facts = load(fit)
    verify_hashes(directory, facts["hashes"])
    record(directory.name, "COMPLETED", exit_code=0, seconds=facts["seconds"], fit_seconds=facts["fit_seconds"],
           peak_rss_mib=facts["peak_rss_mib"])
    return directory


def scores(booster, matrix, classes, rounds, jobs):
    p = booster.predict(matrix, num_iteration=rounds, num_threads=jobs)
    return align_probabilities(p, classes, classes).astype(np.float32)


def work(request):
    start = time.perf_counter()
    conf = load(request)
    scale, name, fold = conf["scale"], conf["name"], conf["fold"]
    cache = FeatureCache(scale)
    if fold is None:
        training, _ = cache.base.partition("closed", "train")
    else:
        training, cal, held = folds(cache.base)[fold]
        training = eligible(training, "closed")
    x, features = design(cache, name, training)
    params = config_for(cache.base, "E005")["params"]
    params["n_estimators"] = conf["rounds"]
    classifier = lgb.LGBMClassifier(**params)
    started = time.perf_counter()
    classifier.fit(x, labels(training, "closed"), feature_name=features,
                   callbacks=[fit_progress(request.parent.name, name)])
    fit_seconds = time.perf_counter() - started
    booster, classes = classifier.booster_, classifier.classes_.tolist()
    assert classes == cache.base.classes("closed")
    assert booster.current_iteration() == conf["rounds"]
    del x
    if fold is None:
        output = request.parent / "model.txt"
        temp = output.with_suffix(".tmp.txt")
        booster.save_model(temp)
        temp.replace(output)
    else:
        output = request.parent / "probabilities.npz"
        values = {}
        for part, rows in (("cal", cal), ("held", held)):
            matrix, names = design(cache, name, rows)
            assert names == features
            values[f"{part}_ids"] = rows.sample_id.to_numpy(dtype=str)
            for rounds in (FULL, HALF):
                values[f"{part}_{rounds}"] = scores(booster, matrix, classes, rounds, params["n_jobs"])
            del matrix
        save_npz(output, **values)
    stats = {"fit_seconds": fit_seconds, "seconds": time.perf_counter() - start, "peak_rss_mib": peak_rss_mb(),
             "fit_rows": len(training), "features": features, "classes": classes, "params": params,
             "config_sha256": sha256(request), "hashes": {output.name: sha256(output)}}
    save(request.parent / "fit.json", stats)
    print(f"finished {request.parent.name} {stats['seconds']:.2f}s RSS {stats['peak_rss_mib']:.1f} MiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("request", type=Path)
    work(parser.parse_args().request)
