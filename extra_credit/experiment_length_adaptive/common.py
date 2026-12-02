"""Locations and experiment records."""

from pathlib import Path
import json

from experiment_improvement.common import PREVIOUS, load, now, save, sha256

ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / "experiment_improvement"
SITE = ("base", "normalized", "proportional", "ensemble")
MODES = ("product", "margin")
LEGACY = {"closed": .6863, "open": .5713}


def log(message):
    line = f"{now()} · {message}"
    print(line, flush=True)
    with (ROOT / "records/research_log.md").open("a") as stream:
        stream.write(f"\n- {line}\n")


def record(run_id, status, **values):
    with (ROOT / "records/attempts.jsonl").open("a") as stream:
        stream.write(json.dumps({"run_id": run_id, "status": status, "at": now(), **values},
                                ensure_ascii=False, allow_nan=False) + "\n")


def verify_hashes(path, recorded):
    assert {filename: sha256(path / filename) for filename in recorded} == recorded
