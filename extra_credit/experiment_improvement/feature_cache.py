"""Extract the new views per cell using the original parser and Round2 functions."""

from contextlib import ExitStack
import hashlib
import time
from zipfile import ZipFile

import numpy as np
import pandas as pd

from experiment_expansion_v3.src import features
from experiment_expansion_v3.src.data import parse_cell
from experiment_expansion_v3.src.experiment import Cache
from experiment_expansion_v3.src.utils import peak_rss_mb, sha256

from .common import PREVIOUS, ROOT, load, save

SHORT_NAMES = [
    *(f"first_{n}_{stat}" for n in (20, 100)
      for stat in ("pos", "neg", "duration", "positive_iat_median", "zero_iat_fraction")),
    *(f"within_{name}_{sign}" for name in ("250ms", "1s", "5s") for sign in ("pos", "neg")),
]


def short_summary(d, t):
    out = []
    for n in (20, 100):
        ds, ts = d[:n], t[:n]
        positive = int(np.count_nonzero(ds > 0))
        dt = np.diff(ts)
        positive_dt = dt[dt > 0]
        out.extend((positive, len(ds) - positive, float(ts[-1] - ts[0]) if len(ts) else 0.,
                    float(np.median(positive_dt)) if len(positive_dt) else 0.,
                    float(np.mean(dt == 0)) if len(dt) else 0.))
    for stop in (0.25, 1., 5.):
        count = int(np.searchsorted(t, stop, side="right"))
        positive = int(np.count_nonzero(d[:count] > 0))
        out.extend((positive, count - positive))
    return out


def build(scale, requests):
    """Requests map a drop count to its extra short-window requirement."""
    start = time.perf_counter()
    base = Cache(scale, PREVIOUS[scale])
    previous = PREVIOUS[scale]
    manifest = pd.read_csv(previous / "data/manifests" / scale / "manifest.csv")
    rows = manifest.loc[manifest.parse_status.eq("OK")].copy()
    assert np.array_equal(rows.sample_id, base.rows.sample_id)
    assert np.array_equal(rows.cache_row, base.rows.cache_row)
    requested = {f"drop{drop}": len(features.FULL_NAMES) for drop in requests if drop != 50}
    requested.update({f"short{drop}": len(SHORT_NAMES) for drop, short in requests.items() if short})
    output = ROOT / "data" / scale
    output.mkdir(parents=True, exist_ok=True)
    marker = output / "cache.json"
    identity = {
        "manifest_hash": base.meta["manifest_hash"],
        "partition_hash": base.meta["partition_hash"],
        "requests": {str(k): v for k, v in requests.items()},
        "code": {path.name: sha256(path) for path in
                 (ROOT / "feature_cache.py", previous / "src/features.py",
                  previous / "src/original_features.py", previous / "src/data.py")},
    }
    if marker.exists():
        saved = load(marker)
        assert saved["identity"] == identity
        assert all(sha256(output / path) == digest for path, digest in saved["hashes"].items())
        return saved

    n_rows = len(rows)
    files = {name: output / f"{name}.npy" for name in requested}
    stats = {}
    if requested:
        arrays = {name: np.lib.format.open_memmap(output / f"{name}.tmp.npy", mode="w+",
                                                  dtype=np.float32, shape=(n_rows, width))
                  for name, width in requested.items()}
        lengths = {drop: np.empty(n_rows, dtype=np.int32) for drop in requests}
        buffers = {drop: [] for drop in requests if drop != 50}
        with ExitStack() as stack:
            archives = {name: stack.enter_context(ZipFile(previous / "inputs" / name))
                        for name in rows.source_archive.unique()}
            for index, row in enumerate(rows.itertuples(index=False)):
                raw = archives[row.source_archive].read(row.relative_path)
                if hashlib.sha256(raw).hexdigest() != row.content_sha256:
                    raise ValueError(f"Content hash mismatch for {row.sample_id}")
                directions, times = parse_cell(raw)
                assert len(times) == row.n_cells
                for drop, short in requests.items():
                    d, t = features.clean(directions, times, drop, features.TMAX, features.RELMAX)
                    lengths[drop][index] = len(t)
                    if drop != 50:
                        buffers[drop].append(features.compact(d, t))
                    if short:
                        arrays[f"short{drop}"][index] = short_summary(d, t)
                if (index + 1) % 768 == 0 or index + 1 == n_rows:
                    for drop, batch in buffers.items():
                        values = features.expand(np.asarray(batch, dtype=float)).astype(np.float32)
                        assert not np.isinf(values).any()
                        arrays[f"drop{drop}"][index + 1 - len(batch):index + 1] = values
                        batch.clear()
                if (index + 1) % 10000 == 0:
                    print(f"{scale} cache {index+1}/{n_rows} RSS={peak_rss_mb():.1f} MiB", flush=True)
        if 50 in lengths:
            assert np.array_equal(lengths[50], rows.n_clean)
        for matrix in arrays.values():
            matrix.flush()
        for name, path in files.items():
            (output / f"{name}.tmp.npy").replace(path)
        for drop, counts in lengths.items():
            stats[f"drop{drop}"] = {
                part: {"n": int(mask.sum()), "raw_empty": int((rows.n_cells[mask] == 0).sum()),
                       "clean_empty": int((counts[mask] == 0).sum()), "clean_cells": int(counts[mask].sum())}
                for part in ("all", "train", "validation", "test")
                for mask in [(rows.partition == part).to_numpy() if part != "all" else np.ones(n_rows, bool)]
            }
    hashes = {path.name: sha256(path) for path in files.values()}
    result = {"identity": identity, "hashes": hashes, "rows": n_rows, "preprocessing": stats,
              "wall_time_sec": time.perf_counter() - start, "peak_rss_mib": peak_rss_mb()}
    save(marker, result)
    return result


class FeatureCache:
    def __init__(self, scale):
        self.base = Cache(scale, PREVIOUS[scale])
        self.path = ROOT / "data" / scale
        self.meta = load(self.path / "cache.json")
        assert self.meta["identity"]["manifest_hash"] == self.base.meta["manifest_hash"]
        assert self.meta["identity"]["partition_hash"] == self.base.meta["partition_hash"]
        self.arrays = {}

    def get(self, name):
        if name in self.arrays:
            return self.arrays[name]
        if name in ("b3", "drop50"):
            result = self.base.view("b3" if name == "b3" else "full")
        else:
            path = self.path / f"{name}.npy"
            assert sha256(path) == self.meta["hashes"][path.name]
            result = np.load(path, mmap_mode="r", allow_pickle=False)
            width = len(SHORT_NAMES) if name.startswith("short") else len(features.FULL_NAMES)
            assert result.dtype == np.float32 and result.shape == (len(self.base.rows), width)
        self.arrays[name] = result
        return result

    def matrix(self, form, rows):
        indices = rows.cache_row.to_numpy()
        blocks = [self.get(f"drop{form['drop']}")[indices]]
        names = list(features.FULL_NAMES)
        if "b3" in form["extra"]:
            blocks.append(self.get("b3")[indices])
            names.extend(f"raw_{name}" for name in features.B3_NAMES)
        if "short" in form["extra"]:
            blocks.append(self.get(f"short{form['drop']}")[indices])
            names.extend(SHORT_NAMES)
        assert len(set(names)) == len(names)
        return (blocks[0] if len(blocks) == 1 else np.column_stack(blocks)), names
