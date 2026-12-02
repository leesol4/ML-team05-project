"""Adapt the original feature code to individual split files and cache batches."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .original_features import BLOCK_NAMES, RELMAX, TMAX, base20, clean, ratios11, seq_blocks

CONFIG = Path(__file__).resolve().parents[1] / "configs/frozen_s1_closed95_multiview.json"
VIEWS = tuple(json.loads(CONFIG.read_text())["views"])
DROP = 50
B3_NAMES = (
    ["N", "Npos", "Nneg", "pos_ratio"]
    + [f"{direction}_run_{stat}" for direction in ("pos", "neg") for stat in ("count", "mean", "std", "max", "p90")]
    + ["duration", "zero_iat_ratio"]
    + [f"positive_iat_{stat}" for stat in ("mean", "median", "std", "p90")]
)
RATIO_NAMES = list(ratios11(pd.DataFrame(columns=B3_NAMES, dtype=float)))
FULL_NAMES = B3_NAMES + RATIO_NAMES + [name for block in BLOCK_NAMES.values() for name in block]
SIZE_NAMES = {"N", "Npos", "Nneg", "pos_run_count", "neg_run_count", "duration"} | {
    f"cumul_{i}" for i in range(100)
}
NOSIZE = [index for index, name in enumerate(FULL_NAMES) if name not in SIZE_NAMES]
MATERIALIZED = ("b3",) + tuple(view for view in VIEWS if view != "nosize")
NAMES = {"b3": B3_NAMES, **dict.fromkeys(VIEWS, FULL_NAMES),
         "nosize": [FULL_NAMES[i] for i in NOSIZE]}


def bounds(n, view):
    if view in ("full", "nosize"):
        return 0, n
    if view.startswith("prefix"):
        return 0, min(n, int(view.removeprefix("prefix")))
    if view.startswith("sl_S"):
        return max(n - int(view.removeprefix("sl_S")), 0), n
    if view == "sl_W1000_3000":
        return min(n, 1000), min(n, 3000)
    raise ValueError(f"Unknown view: {view}")


def select_view(directions, times, view):
    start, stop = bounds(len(times), view)
    directions, times = directions[start:stop], times[start:stop]
    if len(times) and view.startswith("sl_"):
        times = times - times[0]
    return directions, times


def compact(directions, times):
    blocks = seq_blocks(directions, times)
    return np.concatenate([base20(directions, times), *[blocks[name] for name in BLOCK_NAMES]])


def expand(values):
    base = values[:, :len(B3_NAMES)]
    ratios = ratios11(pd.DataFrame(base, columns=B3_NAMES)).to_numpy()
    full = np.column_stack([base, ratios, values[:, len(B3_NAMES):]])
    if np.isinf(full).any():
        raise ValueError("Unexpected infinite original Round2 feature")
    return full


def extract(directions, times, materialized=MATERIALIZED):
    b3 = base20(directions, times)
    d, t = clean(directions, times, DROP, TMAX, RELMAX)
    by_range = {}
    values = {"b3": b3}
    for view in materialized[1:]:
        start, stop = bounds(len(t), view)
        # Identical ranges have identical origins when start=0 after clean.
        key = (start, stop) if start < stop else (0, 0)
        if key not in by_range:
            by_range[key] = compact(*select_view(d, t, view))
        values[view] = by_range[key]
    return values, len(t)
