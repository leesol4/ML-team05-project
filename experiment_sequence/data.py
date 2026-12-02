"""Build one masked fixed-width direction/timing array per original split."""

from contextlib import ExitStack
import hashlib
import time
from zipfile import ZipFile

import numpy as np
import pandas as pd

from experiment_expansion_v3.src.data import parse_cell
from experiment_expansion_v3.src.experiment import Cache
from experiment_expansion_v3.src.features import RELMAX, TMAX, clean
from experiment_expansion_v3.src.utils import peak_rss_mb

from .common import PREVIOUS, ROOT, check_hashes, load, log, record, save, sha256

WIDTH = 1024


def encode(d, t, drop, width=WIDTH):
    """Encode one fragment as direction and log-time-gap channels, padded with zeros."""
    direction, ts = clean(d, t, drop, TMAX, RELMAX)
    n = len(direction)
    result = np.zeros((2, width), dtype=np.float16)
    if n:
        # Compute gaps before selecting the head and tail to avoid a gap across the join.
        intervals = np.diff(ts, prepend=0.)
        half = width // 2
        keep = (np.r_[np.arange(half), np.arange(n - (width - half), n)] if n > width else slice(None))
        result[0, :min(n, width)] = direction[keep]
        result[1, :min(n, width)] = np.minimum(np.log1p(intervals[keep] * 1000.), 10.) / 10.
    return result, n


def build(scale, drop):
    home = PREVIOUS[scale]
    root = ROOT / "data" / scale / f"drop{drop}"
    root.mkdir(parents=True, exist_ok=True)
    baseline = Cache(scale, home)
    identity = {"scale": scale, "drop": drop, "width": WIDTH, "manifest_sha256": baseline.meta["manifest_hash"],
                "partition_sha256": baseline.meta["partition_hash"], "code_sha256": sha256(__file__)}
    marker = root / "cache.json"
    if marker.exists():
        result = load(marker)
        assert result["identity"] == identity
        check_hashes(root, result["hashes"])
        return result
    run_id = f"{scale}-sequence-drop{drop}"
    record(run_id, "RUNNING", **identity)
    start = time.perf_counter()
    log(f"{scale} sequence cache: checking the source manifest for drop{drop}.")
    manifest = pd.read_csv(home / "data/manifests" / scale / "manifest.csv")
    rows = manifest[manifest.parse_status.eq("OK")]
    assert np.array_equal(rows.sample_id, baseline.rows.sample_id)
    assert np.array_equal(rows.cache_row, baseline.rows.cache_row)
    sequence = np.lib.format.open_memmap(root / "inputs.tmp.npy", mode="w+", dtype=np.float16,
                                         shape=(len(rows), 2, WIDTH))
    n = np.zeros(len(rows), dtype=np.int32)
    with ExitStack() as stack:
        archives = {name: stack.enter_context(ZipFile(home / "inputs" / name)) for name in rows.source_archive.unique()}
        for ix, item in enumerate(rows.itertuples(index=False)):
            raw = archives[item.source_archive].read(item.relative_path)
            assert hashlib.sha256(raw).hexdigest() == item.content_sha256
            d, t = parse_cell(raw)
            assert len(t) == item.n_cells
            sequence[ix], n[ix] = encode(d, t, drop)
            if (ix + 1) % 10000 == 0:
                print(f"{run_id} {ix+1:,}/{len(rows):,} RSS={peak_rss_mb():.1f} MiB", flush=True)
    sequence.flush()
    (root / "inputs.tmp.npy").replace(root / "inputs.npy")
    limits = {}
    for part in ("train", "validation", "test", "all"):
        subset = n[rows.partition.eq(part).to_numpy()] if part != "all" else n
        limits[part] = {"rows": len(subset), "empty": int((subset == 0).sum()),
                        "length_limited": int((subset > WIDTH).sum())}
    facts = {"identity": identity, "lengths": limits, "hashes": {"inputs.npy": sha256(root / "inputs.npy")},
             "seconds": time.perf_counter() - start, "peak_rss_mib": peak_rss_mb()}
    save(marker, facts)
    record(run_id, "COMPLETED", seconds=facts["seconds"], peak_rss_mib=facts["peak_rss_mib"])
    log(f"{run_id}: verified {len(rows):,} rows in {facts['seconds']:.1f}s, RSS {facts['peak_rss_mib']:.1f} MiB.")
    return facts


def inputs(scale, drop):
    folder = ROOT / "data" / scale / f"drop{drop}"
    meta = load(folder / "cache.json")
    check_hashes(folder, meta["hashes"])
    x = np.load(folder / "inputs.npy", mmap_mode="r", allow_pickle=False)
    assert x.dtype == np.float16 and x.shape == (meta["lengths"]["all"]["rows"], 2, WIDTH)
    return x
