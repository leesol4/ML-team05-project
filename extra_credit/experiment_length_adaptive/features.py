"""Adaptive summaries computed from a single split with the existing cleaner."""

from contextlib import ExitStack
import hashlib
import time
from zipfile import ZipFile

import numpy as np
import pandas as pd

from experiment_expansion_v3.src.data import parse_cell
from experiment_expansion_v3.src.features import RELMAX, TMAX, clean
from experiment_expansion_v3.src.utils import peak_rss_mb
from experiment_improvement.feature_cache import FeatureCache

from .common import PREVIOUS, ROOT, load, log, record, save, sha256, verify_hashes

FORM = {"drop": 10, "extra": ["b3", "short"]}
PCT = (0.25, 0.5, 0.75)
NORMALIZED = [
    "norm_has_cells", "norm_has_span", "norm_has_both_directions", "norm_transitions_per_gap",
    "norm_iat_posfrac", "norm_iat_q25", "norm_iat_median", "norm_iat_q75",
    *(f"norm_{direction}_{stat}" for direction in ("positive", "negative") for stat in
      ("run_count_per_cell", "run_median_share", "run_max_share",
       "first_elapsed_fraction", "last_elapsed_fraction", "within_direction_iat_median")),
]
PROPORTIONAL = [
    *(f"relative_cell_bin{slot}_{stat}" for slot in range(4) for stat in
      ("positive_fraction", "elapsed_fraction", "transition_fraction", "zero_iat_fraction")),
    *(f"relative_time_bin{slot}_{stat}" for slot in range(4) for stat in
      ("share_positive", "share_negative", "within_positive_fraction")),
]
FEATURES = {"normalized": NORMALIZED, "proportional": PROPORTIONAL}


def fraction(numerator, denominator):
    return numerator / denominator if denominator else np.nan


def normalized(d, t):
    n = len(d)
    span = t[-1] - t[0] if n else 0.
    dt = np.diff(t)
    changes = np.flatnonzero(np.diff(d)) + 1
    positive_gaps = dt[dt > 0]
    scaled_quantiles = np.quantile(positive_gaps / span, PCT) if span else (np.nan,) * len(PCT)
    result = [float(n > 0), float(span > 0), float(len(changes) > 0),
              fraction(len(changes), len(dt)), fraction(len(positive_gaps), len(dt)), *scaled_quantiles]
    starts = np.r_[0, changes] if n else np.empty(0, int)
    lengths = np.diff(np.r_[starts, n])
    for sign in (1, -1):
        runs = lengths[d[starts] == sign]
        times = t[d == sign]
        result.extend((
            fraction(len(runs), n), fraction(np.median(runs), n) if len(runs) else np.nan,
            fraction(runs.max(), n) if len(runs) else np.nan,
            fraction(times[0] - t[0], span) if len(times) else np.nan,
            fraction(times[-1] - t[0], span) if len(times) else np.nan,
            fraction(np.median(np.diff(times)), span) if len(times) > 1 else np.nan,
        ))
    return result


def proportional(d, t):
    n = len(d)
    span = t[-1] - t[0] if n else 0.
    result = []
    for indices in np.array_split(np.arange(n), 4):
        signs = d[indices]
        ts = t[indices]
        diffs = np.diff(ts)
        result.extend((
            fraction(np.count_nonzero(signs > 0), len(signs)),
            fraction(ts[-1] - ts[0], span) if len(ts) else np.nan,
            fraction(np.count_nonzero(np.diff(signs)), len(diffs)),
            fraction(np.count_nonzero(diffs == 0), len(diffs)),
        ))
    positive = np.count_nonzero(d > 0)
    if span:
        bins = np.minimum(np.floor(4 * (t - t[0]) / span).astype(int), 3)
        for slot in range(4):
            mask = bins == slot
            pos = np.count_nonzero(d[mask] > 0)
            neg = np.count_nonzero(mask) - pos
            result.extend((fraction(pos, positive), fraction(neg, n - positive), fraction(pos, pos + neg)))
    else:
        result.extend([np.nan] * 12)
    return result


EXTRACTORS = {"normalized": normalized, "proportional": proportional}


def build(scale, views):
    directory = ROOT / "data" / scale
    marker = directory / "cache.json"
    base = FeatureCache(scale)
    identity = {"manifest_sha256": base.base.meta["manifest_hash"], "views": list(views),
                "partition_sha256": base.base.meta["partition_hash"], "code_sha256": sha256(__file__),
                "base_cache_sha256": sha256(base.path / "cache.json")}
    if marker.exists():
        facts = load(marker)
        assert facts["identity"] == identity
        verify_hashes(directory, facts["hashes"])
        return facts
    directory.mkdir(parents=True, exist_ok=True)
    log(f"{scale} adaptive features: extracting {list(views)} after dropping the first 10 cells.")
    record(f"{scale}-cache", "RUNNING", views=list(views))
    start = time.perf_counter()
    manifest = pd.read_csv(PREVIOUS[scale] / "data/manifests" / scale / "manifest.csv")
    rows = manifest.loc[manifest.parse_status.eq("OK")]
    assert np.array_equal(rows.sample_id, base.base.rows.sample_id)
    assert np.array_equal(rows.cache_row, base.base.rows.cache_row)
    maps = {name: np.lib.format.open_memmap(directory / f"{name}.tmp.npy", mode="w+", dtype=np.float32,
                                          shape=(len(rows), len(FEATURES[name]))) for name in views}
    missing = {name: np.zeros(len(FEATURES[name]), dtype=np.int64) for name in views}
    with ExitStack() as stack:
        archives = {name: stack.enter_context(ZipFile(PREVIOUS[scale] / "inputs" / name))
                    for name in rows.source_archive.unique()}
        for index, row in enumerate(rows.itertuples(index=False)):
            raw = archives[row.source_archive].read(row.relative_path)
            assert hashlib.sha256(raw).hexdigest() == row.content_sha256
            d, t = parse_cell(raw)
            assert len(t) == row.n_cells
            d, t = clean(d, t, FORM["drop"], TMAX, RELMAX)
            for name, matrix in maps.items():
                values = np.array(EXTRACTORS[name](d, t), dtype=np.float32)
                assert not np.isinf(values).any()
                matrix[index] = values
                missing[name] += np.isnan(values)
            if (index + 1) % 10000 == 0:
                print(f"{scale} {index + 1:,}/{len(rows):,} RSS={peak_rss_mb():.1f} MiB", flush=True)
    for name, matrix in maps.items():
        matrix.flush()
        (directory / f"{name}.tmp.npy").replace(directory / f"{name}.npy")
    facts = {"identity": identity, "hashes": {f"{name}.npy": sha256(directory / f"{name}.npy") for name in views},
             "rows": len(rows), "missing": {name: dict(zip(FEATURES[name], data.tolist()))
                                             for name, data in missing.items()},
             "seconds": time.perf_counter() - start, "peak_rss_mib": peak_rss_mb()}
    save(marker, facts)
    record(f"{scale}-cache", "COMPLETED", seconds=facts["seconds"], peak_rss_mib=facts["peak_rss_mib"])
    log(f"{scale} adaptive features: verified {len(rows):,} rows in {facts['seconds']:.2f}s, "
        f"RSS {facts['peak_rss_mib']:.1f} MiB.")
    return facts


def design(base, name, rows):
    x, cols = base.matrix(FORM, rows)
    directory = ROOT / "data" / base.base.dataset
    path = directory / f"{name}.npy"
    assert sha256(path) == load(directory / "cache.json")["hashes"][path.name]
    additions = np.load(path, mmap_mode="r", allow_pickle=False)
    assert additions.shape == (len(base.base.rows), len(FEATURES[name]))
    combined = [*cols, *FEATURES[name]]
    assert len(set(combined)) == len(combined)
    return np.column_stack([x, additions[rows.cache_row.to_numpy()]]), combined
