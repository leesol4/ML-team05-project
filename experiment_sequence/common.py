"""Locations and timestamped records for the sequence experiment."""

import json
from pathlib import Path

from experiment_improvement.common import PREVIOUS, SEED, load, now, save, sha256

ROOT = Path(__file__).resolve().parent
ADAPTIVE = ROOT.parent / "experiment_length_adaptive"
IMPROVEMENT = ROOT.parent / "experiment_improvement"
OLD = {"closed": .6863, "open": .5713}
TASKS = ("closed", "open")


def record(run_id, state, **values):
    with (ROOT / "records/attempts.jsonl").open("a") as stream:
        stream.write(json.dumps({"run_id": run_id, "state": state, "at": now(), **values},
                                ensure_ascii=False, allow_nan=False) + "\n")


def log(message):
    line = f"{now()} · {message}"
    print(line, flush=True)
    with (ROOT / "records/research_log.md").open("a") as stream:
        stream.write(f"\n- {line}\n")


def check_hashes(path, expected):
    assert all(sha256(path / name) == digest for name, digest in expected.items())
