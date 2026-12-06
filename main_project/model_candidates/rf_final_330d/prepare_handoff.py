"""Build the exact S1 record list for the frozen 330D RF replay package."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
SOURCE = Path("/Users/nalin/Downloads/Model_Team_Data")
EXPECTED_SPLIT_SHA256 = "69a4380ffaa75197c1a211b52eaa08c80fc65f64ec0df8dd42e81dcf9b8a7891"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    output = ROOT / "record_manifest.csv"
    if output.exists():
        raise FileExistsError(output)
    metadata = pd.read_csv(SOURCE / "trace_metadata.csv")
    official = SOURCE / "split_manifest.csv"
    if digest(official) != EXPECTED_SPLIT_SHA256:
        raise ValueError("Official split manifest hash changed")
    split = pd.read_csv(official).query("protocol == 'S1'")
    if len(metadata) != 29000 or len(split) != 29000 or not metadata.trace_id.is_unique or not split.trace_id.is_unique:
        raise ValueError("Unexpected metadata or S1 split shape")
    if not np.array_equal(metadata.trace_id.to_numpy(), split.trace_id.to_numpy()):
        raise ValueError("Split row order does not match metadata")
    table = metadata[["trace_id", "source", "url_id", "repeat_id", "label96", "label_binary"]].copy()
    table.insert(0, "dataset_row", np.arange(len(table)))
    table["s1_split"] = split.split.to_numpy()
    table["closed95_fit_original_and_augmented"] = (table.source.eq("mon") & table.s1_split.eq("train")).astype(int)
    table["binary_open96_fit_original_and_augmented"] = table.s1_split.eq("train").astype(int)
    counts = table.groupby(["s1_split", "source"]).size().to_dict()
    expected = {("train", "mon"): 11400, ("train", "unmon"): 6000,
                ("validation", "mon"): 3800, ("validation", "unmon"): 2000,
                ("test", "mon"): 3800, ("test", "unmon"): 2000}
    if counts != expected:
        raise ValueError(f"Unexpected S1 split counts: {counts}")
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        a = table.loc[table.source.eq("mon") & table.s1_split.eq(left), "url_id"]
        b = table.loc[table.source.eq("mon") & table.s1_split.eq(right), "url_id"]
        if np.intersect1d(a, b).size:
            raise ValueError(f"Monitored URL_ID overlap: {left}/{right}")
    table.to_csv(output, index=False)
    print(f"Wrote {output} with {len(table)} rows; sha256={digest(output)}")


if __name__ == "__main__":
    main()
