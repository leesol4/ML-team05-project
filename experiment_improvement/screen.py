"""Launch the frozen Binary fit and verify its completion record."""

import csv
import json
import subprocess
import sys
import time

import pandas as pd

from experiment_expansion_v3.src.utils import sha256

from .common import METRIC, PREVIOUS, ROOT, load, log, now, save, source_files
from .model import candidate_name


def register(record):
    path = ROOT / "records/experiment_registry.csv"
    previous = pd.read_csv(path, keep_default_na=False).to_dict("records") if path.exists() else []
    existing = {row["run_id"]: row for row in previous}
    existing[record["run_id"]] = {**existing.get(record["run_id"], {}), **record}
    fields = list(dict.fromkeys(key for row in existing.values() for key in row))
    temporary = path.with_suffix(".tmp.csv")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(existing.values())
    temporary.replace(path)


def worker(scale, task, form, fold=None, name=None):
    run_id = name or f"{scale}-cv-{task}-{candidate_name(form)}"
    destination = ROOT / "runs" / run_id
    if fold is not None:
        destination /= f"fold_{fold}"
        run_id += f"-fold{fold}"
    destination.mkdir(parents=True, exist_ok=True)
    request_file = destination / "request.json"
    marker = destination / "fit.json"
    settings = {"run_id": run_id, "scale": scale, "task": task, "form": form, "fold": fold,
                "cache_sha256": sha256(ROOT / "data" / scale / "cache.json"),
                "settings_sha256": sha256(PREVIOUS["XL"] / "configs/s_experiments.json"),
                "protocol_sha256": sha256(ROOT / "configs/protocol.md"), "source": source_files()}
    if request_file.exists():
        assert load(request_file) == settings, f"Request changed for {run_id}"
    else:
        save(request_file, settings)
    if marker.exists():
        facts = verify_worker(marker, request_file)
        register({"run_id": run_id, "status": "COMPLETED", "wall_time_sec": facts["wall_time_sec"],
                  "peak_rss_mib": facts["peak_rss_mib"]})
        return destination
    log_path = destination / f"attempt_{len(list(destination.glob('attempt_*.log'))) + 1:02}.log"
    command = [sys.executable, "-B", "-u", "-m", "experiment_improvement.model", str(request_file)]
    record = {"run_id": run_id, "parent_run_id": name or run_id.removesuffix(f"-fold{fold}"),
              "status": "RUNNING", "dataset": scale, "task": task, "stage": "cv" if fold is not None else "fit",
              "feature_set": candidate_name(form), "start_time": now(), "selection_metric": METRIC[task],
              "threshold_policy": "Open FPR cap on separate calibration or Validation",
              "manifest_hash": load(ROOT / "data" / scale / "cache.json")["identity"]["manifest_hash"],
              "command": json.dumps(command), "config_path": str(request_file), "log_path": str(log_path)}
    register(record)
    print(f"{record['start_time']} starting {run_id}", flush=True)
    started = time.perf_counter()
    with log_path.open("w") as stream:
        outcome = subprocess.run(command, cwd=ROOT.parent, stdout=stream, stderr=subprocess.STDOUT, check=False)
    elapsed = time.perf_counter() - started
    with (ROOT / "records/attempts.jsonl").open("a") as stream:
        stream.write(json.dumps({**record, "end_time": now(), "exit_code": outcome.returncode,
                                 "wall_time_sec": elapsed}) + "\n")
    if outcome.returncode:
        register({"run_id": run_id, "status": "FAILED", "end_time": now(), "wall_time_sec": elapsed,
                  "error_summary": f"worker exit {outcome.returncode}", "exit_code": outcome.returncode})
        log(f"{run_id} failed: exit {outcome.returncode}. Log: {log_path.relative_to(ROOT)}")
        raise RuntimeError(f"{run_id} failed; see {log_path}")
    facts = verify_worker(marker, request_file)
    register({"run_id": run_id, "status": "COMPLETED", "end_time": now(),
              "wall_time_sec": facts["wall_time_sec"], "peak_rss_mib": facts["peak_rss_mib"], "exit_code": 0})
    return destination


def verify_worker(marker, request_file):
    facts = load(marker)
    assert facts["request_sha256"] == sha256(request_file)
    for key, path in (("probabilities_sha256", "probabilities.npz"), ("model_sha256", "model.txt")):
        if key in facts:
            assert facts[key] == sha256(marker.parent / path)
    return facts
