"""Shared hashing, serialization, and local process measurements."""

from datetime import datetime
import hashlib
import json
from pathlib import Path
import resource
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261022


def now():
    return datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")


def sha256(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def source_digest(*paths):
    return hashlib.sha256("".join(sha256(path) for path in paths).encode()).hexdigest()


def save_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def peak_rss_mb():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024 * 1024 if sys.platform == "darwin" else 1024)
