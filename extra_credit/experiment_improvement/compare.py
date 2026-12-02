"""Verify that stored XL predictions match the split and confusion matrix."""

import numpy as np
import pandas as pd

from experiment_expansion_v3.src.metrics import evaluate

from .common import METRIC, POINT, load
from .model import labels


def read_saved(directory, part, task, rows, classes):
    with np.load(directory / f"{part}_probabilities.npz", allow_pickle=False) as stored:
        assert np.array_equal(stored["sample_ids"], rows.sample_id)
        assert np.array_equal(stored["classes"], classes)
        p = stored["probabilities"]
    table = pd.read_csv(directory / f"{part}_predictions.csv")
    y = labels(rows, task)
    assert np.array_equal(table.sample_id, rows.sample_id)
    assert np.array_equal(table.source_trace_id, rows.source_trace_id)
    assert np.array_equal(table.true_label, y)
    assert np.isfinite(p).all() and np.allclose(p.sum(axis=1), 1, atol=1e-6)
    pred = table[f"pred_{POINT[task]}"].to_numpy()
    observed = evaluate(task, y, pred, p)
    recorded = load(directory / f"{part}_metrics.json")[POINT[task]]
    for key in ("n", "class_support", "confusion_matrix", METRIC[task]):
        assert recorded[key] == observed[key]
    if task == "open":
        assert recorded["fpr"] == observed["fpr"]
    return p, pred
