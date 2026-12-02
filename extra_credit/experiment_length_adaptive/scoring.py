"""Site ranking and low-FPR operating points."""

import math

import numpy as np


def acceptance(binary: np.ndarray, sites: np.ndarray, mode: str):
    """Return the unchanged best site, the acceptance score and joint probabilities."""
    assert binary.shape == (len(sites), 2)
    best = sites.argmax(axis=1)
    first = sites[np.arange(len(sites)), best]
    score = binary[:, 1] * first
    if mode == "margin":
        runner_up = np.partition(sites, -2, axis=1)[:, -2]
        score = binary[:, 1] * (first - .5 * runner_up)
    elif mode != "product":
        raise ValueError(f"Unknown score mode {mode}")
    probabilities = np.column_stack((binary[:, 1, None] * sites, binary[:, 0])).astype(np.float32)
    assert np.allclose(probabilities.sum(axis=1), 1, atol=1e-6)
    return best, score.astype(np.float32), probabilities


def threshold(y, scores, unknown, cap):
    negative = scores[y == unknown]
    if not len(negative) or not 0 <= cap < 1 or not np.isfinite(scores).all():
        raise ValueError("Invalid negative support, FPR cap or scores")
    index = len(negative) - math.floor(cap * len(negative) + 1e-9) - 1
    cutoff = float(np.partition(negative, index)[index])
    assert np.mean(negative > cutoff) <= cap + 1e-12
    return cutoff


def decide(best, score, unknown, cutoff):
    return np.where(score > cutoff, best, unknown)


def top_k(y, p, k=5):
    # Give ties to the lower class index, consistent with argmax.
    position = p[np.arange(len(y)), y][:, None]
    classes = np.arange(p.shape[1])
    outranked = (p > position) | ((p == position) & (classes < y[:, None]))
    return float((outranked.sum(axis=1) < k).mean())


def open_summary(y, best, pred, unknown):
    mon = y != unknown
    accepted = pred != unknown
    right = best == y
    return {"site_tpr": float((pred[mon] == y[mon]).mean()),
            "fpr": float(accepted[~mon].mean()),
            "rank_top1": float(right[mon].mean()),
            "correct_but_rejected": int((mon & right & ~accepted).sum()),
            "wrong_site_accepted": int((mon & ~right & accepted).sum())}
