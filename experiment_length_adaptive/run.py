"""Score the two recorded LightGBM views and write XL evaluation artifacts."""

import lightgbm as lgb
import numpy as np
import pandas as pd

from experiment_expansion_v3.src.metrics import CAPS, evaluate
from experiment_improvement.model import infer, labels, read_model, save_npz

from .common import PRIOR, load, save, sha256, verify_hashes
from .features import FEATURES, design
from .scoring import acceptance, decide, open_summary, top_k
from .training import FULL, HALF, scores


PRIMARY = "val_fpr_03pct"
CAP_KEYS = {f"val_fpr_{round(cap * 100):02d}pct": cap for cap in CAPS}


def reference(scale, task):
    return PRIOR / "runs" / f"{scale}-final-{task}"


def site_requirements(selection):
    rounds = {}
    for candidate in selection.values():
        site = candidate["site"]
        if site == "ensemble":
            for view in FEATURES:
                rounds.setdefault(view, HALF)
        elif site != "base":
            rounds[site] = FULL
    return rounds


def part_inputs(base, rows, scale, candidates, runs):
    site = {}
    kinds = {entry["site"] for entry in candidates.values()}
    if "base" in kinds:
        model, metadata = read_model(reference(scale, "closed"))
        site["base"] = infer(base, metadata["form"], model, metadata, rows)
        del model
    for view, folder in runs.items():
        meta = load(folder / "fit.json")
        verify_hashes(folder, meta["hashes"])
        model = lgb.Booster(model_file=str(folder / "model.txt"))
        matrix, columns = design(base, view, rows)
        assert columns == meta["features"]
        if view in kinds:
            site[view] = scores(model, matrix, meta["classes"], FULL, 4)
        if "ensemble" in kinds:
            site[f"{view}_half"] = scores(model, matrix, meta["classes"], HALF, 4)
        del matrix, model
    if "ensemble" in kinds:
        site["ensemble"] = (site.pop("normalized_half") + site.pop("proportional_half")) / 2
    output = {}
    if "closed" in candidates:
        mask = rows.binary_label.eq(1).to_numpy()
        output["closed"] = (rows[mask], site[candidates["closed"]["site"]][mask], None, None)
    if "open" in candidates:
        model, metadata = read_model(reference(scale, "binary"))
        binary = infer(base, metadata["form"], model, metadata, rows)
        settings = candidates["open"]
        best, score, probability = acceptance(binary, site[settings["site"]], settings["score"])
        output["open"] = (rows, probability, best, score)
    return output


def store_part(location, part, task, inputs, cutoffs):
    rows, p, best, score = inputs
    y = labels(rows, task)
    predictions = {"argmax": p.argmax(axis=1)}
    if task == "open":
        predictions.update({key: decide(best, score, p.shape[1] - 1, cutoff) for key, cutoff in cutoffs.items()})
    metrics = {key: evaluate(task, y, pred, p) for key, pred in predictions.items()}
    frame = pd.DataFrame({"sample_id": rows.sample_id, "source_trace_id": rows.source_trace_id, "true_label": y,
                          **{f"pred_{key}": pred for key, pred in predictions.items()}})
    if task == "open":
        frame["best_mon_site"], frame["score"] = best, score
        for key, pred in predictions.items():
            metrics[key].update(open_summary(y, best, pred, p.shape[1] - 1))
    else:
        metrics["argmax"]["top5"] = top_k(y, p)
    location.mkdir(parents=True, exist_ok=True)
    frame.to_csv(location / f"{part}_predictions.csv", index=False)
    extra = {"best": best, "score": score} if task == "open" else {}
    save_npz(location / f"{part}_probabilities.npz", sample_ids=rows.sample_id.to_numpy(dtype=str),
             classes=np.arange(p.shape[1]), probabilities=p, **extra)
    save(location / f"{part}_metrics.json", metrics)
    return {f"{part}_{filename}": sha256(location / f"{part}_{filename}")
            for filename in ("predictions.csv", "probabilities.npz", "metrics.json")}
