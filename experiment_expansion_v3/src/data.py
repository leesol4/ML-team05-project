"""Build a content-addressed BWR cache from two inner archives."""

import argparse
from collections import Counter, defaultdict
import hashlib
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import re
import stat
import time
from zipfile import ZipFile

import numpy as np
import pandas as pd

from . import features
from .utils import ROOT, SEED, now, peak_rss_mb, save_json, sha256, source_digest

PARTS = ("train", "validation", "test")
BATCH = 768
NAME = re.compile(r"(\d+(?:-\d+)?)_(?:split_([0-4])|join)\.cell")
TIME_ZERO_TOL = 1e-12


def identity(relative_path, monitored):
    name = PurePosixPath(relative_path).name
    match = NAME.fullmatch(name)
    if not match or ("-" in match[1]) != monitored:
        raise ValueError(f"Unrecognized cell name: {relative_path}")
    group, index = match.groups()
    site = int(group.split("-")[0]) if monitored else None
    namespace = "MON" if monitored else "UNMON"
    return f"{namespace}:{group}", site, int(index) if index is not None else None


def parse_cell(raw, audit=None):
    if not raw.strip():
        return np.empty(0, dtype=np.int8), np.empty(0, dtype=float)
    values = np.loadtxt(BytesIO(raw), delimiter="\t", ndmin=2, comments=None)
    if values.shape[1] != 3:
        raise ValueError("Expected time, direction, and signed size columns")
    times, directions, signed_size = values.T
    if not np.isfinite(values).all() or np.any(times < -TIME_ZERO_TOL) or np.any(np.diff(times) < 0):
        raise ValueError("Invalid time or non-finite value")
    if not np.isin(directions, [-1, 1]).all() or not np.array_equal(signed_size, directions * 512):
        raise ValueError("Invalid direction or signed size")
    negative = times < 0
    if negative.any():
        if audit is not None:
            audit.update(clamped_timestamps=int(negative.sum()), min_original_time=float(times[0]))
        times[negative] = 0
    return directions.astype(np.int8), times


def allocate_groups(groups, seed, inherited=None):
    inherited = inherited or {}
    by_site = defaultdict(list)
    for group, label in groups.items():
        by_site[label].append(group)
    rng = np.random.default_rng(seed)
    assignments = {}
    for label in sorted(by_site, key=lambda site: -1 if site is None else site):
        group_ids = by_site[label]
        members = rng.permutation(sorted(group for group in group_ids if group not in inherited))
        n = len(group_ids)
        if n < 5:
            raise ValueError(f"Need at least five visits for each class, found {n} for {label}")
        held = max(1, round(n * .2))
        existing = {group: inherited[group] for group in group_ids if group in inherited}
        baseline = Counter(existing.values())
        target = dict(zip(PARTS, (n - 2 * held, held, held)))
        if any(baseline[part] > target[part] for part in PARTS):
            raise ValueError(f"Cannot retain all inherited groups at 60/20/20 for label {label}")
        assignments.update(existing)
        start = 0
        for part in PARTS:
            end = start + target[part] - baseline[part]
            assignments.update(dict.fromkeys(members[start:end], part))
            start = end
        assert start == len(members)
    return assignments


def safe_members(archive):
    files = []
    for member in archive.infolist():
        path = PurePosixPath(member.filename)
        if path.is_absolute() or ".." in path.parts or stat.S_ISLNK(member.external_attr >> 16):
            raise ValueError(f"Unsafe archive path: {path}")
        if not member.is_dir():
            files.append(member.filename)
    if len(files) != len(set(files)):
        raise ValueError("Duplicate ZIP paths")
    return sorted(files)


def collect_entries(archives):
    sources, entries, groups = [], [], {}
    group_indices = defaultdict(set)
    group_joins = set()
    for monitored, path in archives:
        with ZipFile(path) as z:
            paths = safe_members(z)
        sources.append({"archive": path.name, "files": len(paths), "bytes": path.stat().st_size,
                        "sha256": sha256(path), "is_monitored": int(monitored)})
        for name in paths:
            group, site, index = identity(name, monitored)
            if index is None:
                if group in group_joins:
                    raise ValueError(f"Repeated join: {group}")
                group_joins.add(group)
            else:
                if index in group_indices[group]:
                    raise ValueError(f"Repeated split {index}: {group}")
                group_indices[group].add(index)
                groups[group] = site
            entries.append((path, name, group, site, index, monitored))
    incomplete = [group for group, indices in group_indices.items() if indices != set(range(5))]
    if incomplete or group_joins - groups.keys():
        raise ValueError(f"Invalid split groups: {incomplete[:10]}; orphan joins={len(group_joins - groups.keys())}")
    return sources, entries, groups


def store_batch(arrays, batch, end, nan_counts, names):
    start = end - len(batch["b3"])
    for view, matrix in arrays.items():
        if view == "nosize":
            values = arrays["full"][start:end, features.NOSIZE]
        elif view == "b3":
            values = np.asarray(batch[view], dtype=float)
        else:
            values = features.expand(np.asarray(batch[view]))
        values = values.astype(np.float32)
        if np.isinf(values).any():
            raise ValueError(f"Infinite float32 values in view {view}")
        matrix[start:end] = values
        nan_counts[view] += np.isnan(values).sum(axis=0)
    for values in batch.values():
        values.clear()
    assert all(len(names[view]) == matrix.shape[1] for view, matrix in arrays.items())


def dataset_summary(manifest, feature_counts):
    included = manifest[manifest.parse_status.eq("OK")]
    quality = {}
    for (kind, part), frame in pd.concat(
        [included, included.assign(partition="all")], ignore_index=True
    ).groupby(["is_monitored", "partition"]):
        row = {"instances": len(frame), "groups": frame.source_trace_id.nunique(),
               "sites": frame.site_id.nunique(), "raw_empty": int(frame.n_cells.eq(0).sum()),
               "after_tmax_le_50": int(frame.n_tmax.le(50).sum()),
               "after_tmax_empty": int(frame.n_tmax.eq(0).sum()),
               "after_drop_empty": int(frame.n_drop.eq(0).sum()),
               "clean_empty": int(frame.n_clean.eq(0).sum()),
               "window_empty": int(frame.n_clean.le(1000).sum()),
               "starts_at_zero": int(frame.first_time.eq(0).sum()),
               "positive_cells": int(frame.n_positive.sum())}
        for column in ["n_cells", "n_tmax", "n_drop", "n_clean"]:
            row[column] = {"total": int(frame[column].sum()),
                           "quantiles": frame[column].quantile([0, .25, .5, .75, .95, 1]).to_list()}
        row["max_last_time_s"] = float(frame.last_time.max())
        row["shares_full_rows"] = {view: int((frame.n_clean <= int(view.split("x")[-1].split("S")[-1])).sum())
                                   for view in features.VIEWS if view.startswith(("prefix", "sl_S"))}
        quality[f"{'MON' if kind else 'UNMON'}-{part}"] = row

    duplicate_groups = included[included.n_cells.gt(0)].groupby("content_sha256").agg(
        instances=("sample_id", "size"), groups=("source_trace_id", "nunique"),
        partitions=("partition", "nunique"))
    summary = {"eda": quality, "excluded_join": int(manifest.parse_status.eq("EXCLUDED_JOIN").sum()),
               "malformed": int(manifest.parse_status.eq("INVALID").sum()),
               "nonempty_exact_duplicate_hashes": int(duplicate_groups.instances.gt(1).sum()),
               "nonempty_cross_group_hashes": int(duplicate_groups.groups.gt(1).sum()),
               "nonempty_cross_partition_hashes": int(duplicate_groups.partitions.gt(1).sum()),
               "nan_counts_by_feature": feature_counts}
    return summary


def build_cache(mon, unmon, dataset, root=ROOT, seed=SEED, previous=None,
                frozen_assignments=None, view_names=None):
    started = time.perf_counter()
    archives = [(True, mon), (False, unmon)]
    sources, entries, groups = collect_entries(archives)
    if frozen_assignments is None:
        assignment = allocate_groups(groups, seed, None if previous is None else previous.assignments)
    else:
        if previous is not None or groups.keys() != frozen_assignments.keys():
            raise ValueError("The frozen partition must cover exactly the input visits")
        assignment = frozen_assignments
    sites = sorted({site for site in groups.values() if site is not None})
    class_map = {site: i for i, site in enumerate(sites)}
    size = sum(index is not None for (_, _, _, _, index, _) in entries)
    manifest = []
    feature_dir = root / "data/features" / dataset
    manifest_dir = root / "data/manifests" / dataset
    partition_dir = root / "data/partitions" / dataset
    for directory in [feature_dir, manifest_dir, partition_dir]:
        directory.mkdir(parents=True, exist_ok=True)
    if (feature_dir / "cache.json").exists():
        raise FileExistsError(f"Completed cache already exists: {feature_dir}")
    view_names = tuple(features.NAMES) if view_names is None else view_names
    arrays = {view: np.lib.format.open_memmap(feature_dir / f"{view}.npy", mode="w+",
                                            dtype=np.float32, shape=(size, len(features.NAMES[view])))
              for view in view_names}
    nan_counts = {view: np.zeros(matrix.shape[1], dtype=np.int64) for view, matrix in arrays.items()}
    batch = {view: [] for view in view_names if view != "nosize"}
    row = 0
    reused_rows = 0
    changed_rows = 0
    for monitored, path in archives:
        with ZipFile(path) as archive:
            for archive_path, relative_path, group, site, index, _ in entries:
                if archive_path != path:
                    continue
                part = assignment[group] if index is not None else None
                ident = f"{group}/split_{index}" if index is not None else f"{group}/join"
                info = {"sample_id": ident, "source_archive": path.name, "relative_path": relative_path,
                        "is_monitored": int(monitored), "site_id": site, "source_trace_id": group,
                        "split_index": index, "partition": part, "cache_row": None, "n_cells": None,
                        "clamped_timestamps": 0, "min_original_time": None,
                        "open_label": class_map.get(site, len(sites)), "binary_label": int(monitored)}
                manifest.append(info)
                if index is None:
                    info.update(parse_status="EXCLUDED_JOIN", exclusion_reason="not_individual_split")
                    continue
                raw = archive.read(relative_path)
                digest = hashlib.sha256(raw).hexdigest()
                old = previous.rows.get(ident) if previous is not None else None
                if old is not None and old.content_sha256 == digest:
                    if batch["b3"]:
                        store_batch(arrays, batch, row, nan_counts, features.NAMES)
                    for name, array in arrays.items():
                        vector = previous.views[name][old.cache_row]
                        array[row] = vector
                        nan_counts[name] += np.isnan(vector)
                    for field in ("n_cells", "n_positive", "n_tmax", "n_drop", "n_clean", "first_time",
                                  "last_time", "clamped_timestamps", "min_original_time"):
                        info[field] = getattr(old, field)
                    info.update(cache_row=row, parse_status="OK", exclusion_reason="", content_sha256=digest)
                    reused_rows += 1
                    row += 1
                    if row % 5000 == 0:
                        print(f"{now()} {dataset} processed {row}/{size}, reused={reused_rows}, "
                              f"RSS={peak_rss_mb():.1f} MiB", flush=True)
                    continue
                changed_rows += old is not None
                try:
                    d, t = parse_cell(raw, audit=info)
                except ValueError as problem:
                    print(f"INVALID {relative_path}: {problem}", flush=True)
                    info.update(parse_status="INVALID", exclusion_reason=str(problem), content_sha256=digest)
                    continue
                n_tmax = int(np.searchsorted(t, features.TMAX, side="right"))
                values, n_clean = features.extract(d, t, tuple(batch))
                info.update(cache_row=row, parse_status="OK", exclusion_reason="", n_cells=len(t),
                            n_positive=int((d > 0).sum()), n_tmax=n_tmax,
                            n_drop=max(0, n_tmax - features.DROP), n_clean=n_clean,
                            first_time=float(t[0]) if len(t) else None,
                            last_time=float(t[-1]) if len(t) else None, content_sha256=digest)
                for view, vector in values.items():
                    batch[view].append(vector)
                row += 1
                if len(batch["b3"]) >= BATCH:
                    store_batch(arrays, batch, row, nan_counts, features.NAMES)
                if row % 5000 == 0:
                    print(f"{now()} {dataset} parsed {row}/{size} RSS={peak_rss_mb():.1f} MiB", flush=True)

    if batch["b3"]:
        store_batch(arrays, batch, row, nan_counts, features.NAMES)
    frame = pd.DataFrame.from_records(manifest)
    for col in ("site_id", "split_index", "cache_row", "n_cells", "n_positive", "n_tmax", "n_drop", "n_clean"):
        frame[col] = frame[col].astype("Int64")
    manifest_path = manifest_dir / "manifest.csv"
    frame.to_csv(manifest_path, index=False)
    feature_counts = {view: {name: int(count) for name, count in zip(features.NAMES[view], counts) if count}
                      for view, counts in nan_counts.items()}
    format_summary = dataset_summary(frame, feature_counts)
    save_json(manifest_dir / "eda.json", format_summary)
    if row != size:
        raise ValueError(f"Parsed {row} of {size}; inspect invalid rows in {manifest_path}")
    included = frame[frame.parse_status.eq("OK")].copy()
    assert included.sample_id.is_unique and included.cache_row.to_list() == list(range(size))
    assert included.groupby("source_trace_id").partition.nunique().eq(1).all()
    assert included.groupby("source_trace_id").size().eq(5).all()
    assert included.groupby("source_trace_id").open_label.nunique().eq(1).all()
    by_part = {part: set(included.loc[included.partition.eq(part), "source_trace_id"]) for part in PARTS}
    intersections = {f"{a}/{b}": len(by_part[a] & by_part[b]) for i, a in enumerate(PARTS) for b in PARTS[i+1:]}
    assert not any(intersections.values())
    assert all(included.loc[included.partition.eq(part), "open_label"].nunique() == len(sites) + 1 for part in PARTS)

    partition_path = partition_dir / "partition.csv"
    included[["sample_id", "source_trace_id", "partition", "cache_row", "open_label", "binary_label"]].to_csv(
        partition_path, index=False)
    included.groupby(["partition", "open_label"]).agg(
        groups=("source_trace_id", "nunique"), instances=("sample_id", "size")
    ).to_csv(partition_dir / "support.csv")
    common = groups.keys() & previous.assignments.keys() if previous is not None else set()
    assert all(assignment[group] == previous.assignments[group] for group in common)
    save_json(partition_dir / "verification.json",
              {"groups_by_partition": {p: len(g) for p, g in by_part.items()}, "group_intersections": intersections,
               "unique_sample_ids": bool(included.sample_id.is_unique), "five_splits_per_group": True,
               "all_classes_in_each_part": True, "seed": seed, "partition_hash": sha256(partition_path),
               "inherited_from": previous.scale if previous else None, "common_groups": len(common),
               "cross_scale_partition_changes": 0})
    label_map = {"closed": {str(index): site for site, index in class_map.items()},
                 "open": {**{str(index): site for site, index in class_map.items()}, str(len(sites)): "UNMON"},
                 "binary": {"0": "UNMON", "1": "MON"}}
    save_json(manifest_dir / "class_mapping.json", label_map)
    for item in arrays.values():
        item.flush()
    np.save(feature_dir / "sample_ids.npy", included.sample_id.to_numpy(dtype=str))
    manifest_hash = sha256(manifest_path)
    hash_sources = [Path(__file__), Path(features.__file__), Path(features.__file__).with_name("original_features.py"),
                    features.CONFIG]
    feature_version = source_digest(*hash_sources)
    record = {"dataset": dataset, "sources": sources, "n_samples": size, "n_groups": len(groups), "n_sites": len(sites),
              "cache_reuse": {"source": previous.scale if previous else None, "reused_rows": reused_rows,
                              "same_id_changed_content_rows": changed_rows, "new_or_reextracted_rows": size-reused_rows},
              "manifest_hash": manifest_hash, "partition_hash": sha256(partition_path), "feature_version": feature_version,
              "cache_key": hashlib.sha256(f"{manifest_hash}:{feature_version}".encode()).hexdigest(),
              "sample_ids_hash": sha256(feature_dir / "sample_ids.npy"),
              "views": {view: {"names": features.NAMES[view], "sha256": sha256(feature_dir / f"{view}.npy")}
                        for view in arrays},
              "wall_time_sec": round(time.perf_counter() - started, 3), "peak_rss_mb": round(peak_rss_mb(), 3)}
    save_json(feature_dir / "cache.json", record)
    print({key: record[key] for key in ("dataset", "n_samples", "n_groups", "n_sites", "wall_time_sec", "peak_rss_mb")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="S")
    parser.add_argument("--mon", type=Path, default=ROOT / "inputs/mon_25.zip")
    parser.add_argument("--unmon", type=Path, default=ROOT / "inputs/unmon_5000.zip")
    args = parser.parse_args()
    build_cache(args.mon, args.unmon, args.dataset)
