"""Verify the saved Closed95 and Open96 scores and decisions."""

import numpy as np
import pandas as pd

from experiment_improvement.compare import read_saved
from experiment_length_adaptive.run import CAP_KEYS, PRIMARY
from experiment_length_adaptive.scoring import decide, threshold

from .common import ROOT


def read_evaluation(cache, scale, part, task, cutoffs):
    directory = ROOT / "runs" / scale / task
    rows, y = cache.partition(task, part)
    probability, pred = read_saved(directory, part, task, rows, cache.classes(task))
    best, score = None, None
    if task == "open":
        with np.load(directory / f"{part}_probabilities.npz", allow_pickle=False) as saved:
            best, score = saved["best"], saved["score"]
        assert np.array_equal(score, probability[:, :-1].max(axis=1))
        assert np.array_equal(probability[np.arange(len(rows)), best], score)
        raw = pd.read_csv(directory / f"{part}_predictions.csv")
        assert np.array_equal(pred, decide(best, score, probability.shape[1] - 1, cutoffs[PRIMARY]))
        for key, cutoff in cutoffs.items():
            assert np.array_equal(raw[f"pred_{key}"], decide(best, score, probability.shape[1] - 1, cutoff))
            if part == "validation":
                assert cutoff == threshold(y, score, probability.shape[1] - 1, CAP_KEYS[key])
    else:
        assert np.array_equal(pred, probability.argmax(axis=1))
    return rows, (probability, pred, best, score)
