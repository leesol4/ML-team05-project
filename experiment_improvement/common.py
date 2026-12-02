"""Locations, records and immutable stage markers for the new experiment."""

from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

from experiment_expansion_v3.src.utils import sha256

ROOT = Path(__file__).resolve().parent
PREVIOUS = {"S": ROOT.parent / "experiment_workspace",
            "XL": ROOT.parent / "experiment_expansion_v3"}
TASKS = ("binary", "closed", "open")
SEED = 20261022
POINT = {"binary": "fixed_0.5", "closed": "argmax", "open": "val_fpr_03pct"}
METRIC = {"binary": "monitored_f1", "closed": "accuracy", "open": "site_tpr"}
REFERENCE = {"S": dict(zip(TASKS, ("E001", "E008", "E009"))),
             "XL": {"closed": "XL008", "open": "XL009"}}
LEGACY = {"closed": .6863, "open": .5713}


def now():
    return datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")


def load(path):
    return json.loads(path.read_text())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.json")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def log(message):
    line = f"{now()} · {message}"
    print(line, flush=True)
    with (ROOT / "records/research_log.md").open("a") as output:
        output.write(f"\n- {line}\n")


def source_files():
    """Fingerprint behavior-affecting source without invalidating plots or tests."""
    names = ("common.py", "feature_cache.py", "model.py")
    original = PREVIOUS["XL"] / "src"
    files = [*(ROOT / name for name in names),
             *(original / name for name in ("data.py", "features.py", "original_features.py",
                                            "experiment.py", "metrics.py"))]
    return {str(path.relative_to(ROOT.parent)): sha256(path) for path in files}
