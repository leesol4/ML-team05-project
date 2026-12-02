"""Fit masked sequence classifiers with a resumable epoch checkpoint."""

import argparse
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiment_expansion_v3.src.experiment import Cache
from experiment_expansion_v3.src.utils import peak_rss_mb
from experiment_improvement.model import eligible, folds, labels, save_npz

from .common import PREVIOUS, ROOT, SEED, check_hashes, load, now, record, save, sha256
from .data import inputs

MAX_EPOCHS = 24
BATCH = 128


class SequenceNet(nn.Module):
    def __init__(self, channels, classes):
        super().__init__()
        widths = (16, 32, 48)
        self.strides = (4, 2, 2)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Conv1d(left, right, kernel, stride=stride, padding=kernel // 2),
                          nn.GroupNorm(4, right), nn.ReLU())
            for left, right, kernel, stride in zip((channels, *widths[:-1]), widths, (9, 7, 5), self.strides)
        ])
        self.output = nn.Sequential(nn.Linear(5 * widths[-1] + 1, 96), nn.ReLU(),
                                    nn.Dropout(.15), nn.Linear(96, classes))

    def forward(self, x):
        # Directions are signed. Zero marks padding at every convolution stride.
        mask = x[:, :1].ne(0)
        coverage = mask.to(x.dtype).mean(dim=2)
        for stride, block in zip(self.strides, self.blocks):
            x = block(x)
            mask = mask[:, :, ::stride]
            x = x * mask
        # Pool four time bins. Padded positions contribute neither a value nor a count.
        bins = x.reshape(x.shape[0], x.shape[1], 4, -1).sum(dim=-1)
        support = mask.reshape(mask.shape[0], 1, 4, -1).sum(dim=-1)
        means = (bins / support.clamp_min(1)).flatten(1)
        maximum = x.amax(dim=2)
        return self.output(torch.cat((means, maximum, coverage), dim=1))


def setup_torch():
    torch.set_num_threads(4)


def tensors(sequences, indices, channels):
    return torch.from_numpy(sequences[indices, :channels, :].astype(np.float32))


def infer(model, sequences, rows, channels):
    model.eval()
    pieces = []
    indexes = rows.cache_row.to_numpy()
    with torch.inference_mode():
        for start in range(0, len(indexes), 256):
            logits = model(tensors(sequences, indexes[start:start + 256], channels))
            pieces.append(logits.softmax(dim=1).numpy())
    result = np.concatenate(pieces)
    assert np.isfinite(result).all() and np.allclose(result.sum(1), 1, atol=1e-6)
    return result


def save_torch(path, payload):
    tmp = path.with_suffix(".tmp.pt")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_model(path):
    setup_torch()
    state = torch.load(path / "model.pt", map_location="cpu", weights_only=True)
    model = SequenceNet(state["channels"], state["classes"])
    model.load_state_dict(state["weights"])
    return model, state["channels"]


def train_epoch(model, optimizer, sequences, indices, y, channels, seed):
    torch.manual_seed(seed)
    order = np.random.default_rng(seed).permutation(len(y))
    model.train()
    total = 0.
    for start in range(0, len(y), BATCH):
        batch = order[start:start + BATCH]
        x = tensors(sequences, indices[batch], channels)
        truth = torch.from_numpy(y[batch])
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x), truth)
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()
        total += float(loss.detach()) * len(batch)
    return total / len(y)


def run_directory(scale, candidate, fold=None):
    return ROOT / "runs" / f"{scale}-{candidate}-{'final' if fold is None else f'fold{fold}'}"


def run_fit(scale, candidate, channels, drop, fold=None, epochs=MAX_EPOCHS):
    directory = run_directory(scale, candidate, fold)
    directory.mkdir(parents=True, exist_ok=True)
    request, fit = directory / "config.json", directory / "fit.json"
    identity = {"scale": scale, "drop": drop, "channels": channels, "fold": fold, "epochs": epochs,
                "cache_sha256": sha256(ROOT / "data" / scale / f"drop{drop}" / "cache.json"),
                "protocol_sha256": sha256(ROOT / "configs/protocol.md"), "training_code_sha256": sha256(__file__)}
    if request.exists():
        assert load(request) == identity
    else:
        save(request, identity)
    if fit.exists():
        result = load(fit)
        assert result["config_sha256"] == sha256(request)
        check_hashes(directory, result["hashes"])
        return result
    attempt = directory / f"attempt_{len(list(directory.glob('attempt_*.log'))) + 1:02}.log"
    command = [sys.executable, "-B", "-u", "-m", "experiment_sequence.training", str(request)]
    record(directory.name, "RUNNING", log=str(attempt.relative_to(ROOT)), command=command, config=identity)
    print(f"{now()} starting {directory.name}", flush=True)
    with attempt.open("w") as out:
        result = subprocess.run(command, cwd=ROOT.parent, stdout=out, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        record(directory.name, "FAILED", exit_code=result.returncode, log=str(attempt.relative_to(ROOT)))
        raise RuntimeError(f"{directory.name} failed, see {attempt}")
    facts = load(fit)
    check_hashes(directory, facts["hashes"])
    record(directory.name, "COMPLETED", seconds=facts["seconds"], peak_rss_mib=facts["peak_rss_mib"],
           best_epoch=facts["best_epoch"])
    return facts


def worker(request: Path):
    setup_torch()
    conf = load(request)
    scale, drop, channels, fold = (conf[k] for k in ("scale", "drop", "channels", "fold"))
    cache = Cache(scale, PREVIOUS[scale])
    seq = inputs(scale, drop)
    if fold is None:
        train, y = cache.partition("closed", "train")
    else:
        fit, cal, held = folds(cache)[fold]
        train = eligible(fit, "closed")
        y = labels(train, "closed")
        stopping = eligible(cal, "closed")
        y_stopping = labels(stopping, "closed")
    classes = cache.classes("closed")
    assert classes == list(range(len(classes))) and set(y) == set(classes)
    torch.manual_seed(SEED)
    model = SequenceNet(channels, len(classes))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.001)
    checkpoint = request.parent / "epoch.pt"
    request_sha = sha256(request)
    advance = [1, 0, float("inf"), 0.]
    best = None
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert saved["config_sha256"] == request_sha
        model.load_state_dict(saved["current"])
        optimizer.load_state_dict(saved["optimizer"])
        advance = [saved["last_epoch"] + 1, saved["best_epoch"], saved["best_loss"], saved["seconds"]]
        best = saved["best"]
    first, best_epoch, best_loss, seconds = advance
    index = train.cache_row.to_numpy()
    for epoch in range(first, conf["epochs"] + 1):
        if fold is not None and epoch > 10 and epoch - best_epoch > 5:
            break
        tick = time.perf_counter()
        loss = train_epoch(model, optimizer, seq, index, y, channels, SEED + epoch)
        dev = None
        if fold is None:
            best_epoch = epoch
        else:
            p = infer(model, seq, stopping, channels)
            dev = float(-np.log(p[np.arange(len(p)), y_stopping].clip(1e-12)).mean())
            if dev < best_loss - 1e-7:
                best_epoch, best_loss = epoch, dev
                best = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
        seconds += time.perf_counter() - tick
        save_torch(checkpoint, {"config_sha256": request_sha, "last_epoch": epoch, "best_epoch": best_epoch,
                                "best_loss": best_loss, "seconds": seconds, "current": model.state_dict(),
                                "optimizer": optimizer.state_dict(), "best": best})
        print(f"{now()} epoch={epoch}/{conf['epochs']} train={loss:.5f} dev={dev} "
              f"best={best_epoch} RSS={peak_rss_mb():.1f} MiB", flush=True)
    paths = {"model.pt": request.parent / "model.pt"}
    if fold is not None:
        model.load_state_dict(best)
        path = request.parent / "probabilities.npz"
        save_npz(path, cal=infer(model, seq, cal, channels), held=infer(model, seq, held, channels),
                 cal_ids=cal.sample_id.to_numpy(dtype=str), held_ids=held.sample_id.to_numpy(dtype=str))
        paths["probabilities.npz"] = path
    save_torch(paths["model.pt"], {"channels": channels, "classes": len(classes), "weights": model.state_dict()})
    facts = {"seconds": seconds, "best_epoch": best_epoch, "rows": len(train), "classes": classes,
             "peak_rss_mib": peak_rss_mb(), "config_sha256": request_sha,
             "hashes": {name: sha256(path) for name, path in paths.items()}}
    save(request.parent / "fit.json", facts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("request", type=Path)
    worker(parser.parse_args().request)
