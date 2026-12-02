"""Evaluate fixed class columns and validation-derived open operating points."""

import math

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score, roc_curve

CAPS = (0.01, 0.02, 0.03, 0.05)


def align_probabilities(probabilities, fitted_classes, classes):
    fitted_classes = np.asarray(fitted_classes)
    classes = np.asarray(classes)
    if len(np.unique(fitted_classes)) != len(classes) or set(fitted_classes) != set(classes):
        raise ValueError(f"Fitted classes {fitted_classes} do not match expected {classes}")
    if probabilities.ndim != 2 or probabilities.shape[1] != len(classes):
        raise ValueError("Invalid probability matrix shape")
    columns = [int(np.flatnonzero(fitted_classes == label)[0]) for label in classes]
    aligned = probabilities[:, columns]
    if not np.isfinite(aligned).all() or np.any(aligned < 0) or not np.allclose(aligned.sum(1), 1, atol=1e-6):
        raise ValueError("Invalid class probabilities")
    return aligned


def open_predictions(probabilities, unmon, threshold):
    monitored = probabilities[:, :unmon]
    return np.where(monitored.max(axis=1) > threshold, monitored.argmax(axis=1), unmon)


def choose_threshold(y, probabilities, unmon, cap):
    if not 0 <= cap < 1:
        raise ValueError("FPR cap must be in [0, 1)")
    scores = probabilities[y == unmon, :unmon].max(axis=1)
    if not len(scores):
        raise ValueError("Validation has no UNMON rows")
    # The highest rejected score is index k in descending order. Ties stay rejected.
    k = math.floor(cap * len(scores) + 1e-9)
    index = len(scores) - k - 1
    threshold = float(np.partition(scores, index)[index])
    if np.mean(scores > threshold) > cap + 1e-12:
        raise ValueError("Validation false positive rate exceeds the requested cap")
    return threshold


def predictions(task, probabilities, thresholds=None):
    if task == "binary":
        return {"fixed_0.5": (probabilities[:, 1] >= .5).astype(int)}
    result = {"argmax": probabilities.argmax(axis=1)}
    if task == "open" and thresholds:
        for name, threshold in thresholds.items():
            result[name] = open_predictions(probabilities, probabilities.shape[1] - 1, threshold)
    return result


def from_confusion(task, matrix):
    total = int(matrix.sum())
    diagonal = matrix.diagonal()
    support, assigned = matrix.sum(axis=1), matrix.sum(axis=0)
    denominator = support + assigned
    f1 = np.divide(2 * diagonal, denominator, out=np.zeros(len(diagonal)), where=denominator > 0)
    common = {"n": total, "accuracy": float(diagonal.sum() / total), "macro_f1": float(f1.mean())}
    if task == "closed":
        return common
    if task == "binary":
        tn, fp, fn, tp = (int(x) for x in matrix.ravel())
        return {**common, "monitored_f1": float(f1[1]), "tpr": tp / max(tp + fn, 1),
                "fpr": fp / max(fp + tn, 1), "monitored_precision": tp / max(tp + fp, 1),
                "tp": tp, "fn": fn, "fp": fp, "tn": tn}
    n_m, n_u = int(support[:-1].sum()), int(support[-1])
    c_m, d_m = int(diagonal[:-1].sum()), int(matrix[:-1, :-1].sum())
    f_u, c_u = int(matrix[-1, :-1].sum()), int(diagonal[-1])
    return {**common, "n_m": n_m, "n_u": n_u, "c_m": c_m, "d_m": d_m, "f_u": f_u, "c_u": c_u,
            "site_tpr": c_m / max(n_m, 1), "detection_tpr": d_m / max(n_m, 1),
            "fpr": f_u / max(n_u, 1), "detection_precision": d_m / max(d_m + f_u, 1),
            "site_precision": c_m / max(d_m + f_u, 1), "macro_f1_mon": float(f1[:-1].mean())}


def evaluate(task, y, pred, probabilities):
    classes = np.arange(probabilities.shape[1])
    matrix = confusion_matrix(y, pred, labels=classes)
    assert matrix.sum() == len(y)
    result = {**from_confusion(task, matrix), "class_support": matrix.sum(1).tolist(),
              "confusion_matrix": matrix.tolist()}
    if task == "open":
        result["mon_unmon_confusion_matrix"] = [
            [result["c_u"], result["f_u"]], [result["n_m"] - result["d_m"], result["d_m"]]]
    if task == "binary":
        scores = probabilities[:, 1]
        fpr, tpr, _ = roc_curve(y, scores, drop_intermediate=False)
        result.update(roc_auc=float(roc_auc_score(y, scores)),
                      average_precision=float(average_precision_score(y, scores)),
                      descriptive_roc_tpr_at_fpr_1pct=float(tpr[fpr <= .01].max()))
    return result
