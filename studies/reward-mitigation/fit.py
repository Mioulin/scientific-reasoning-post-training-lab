"""Matched preference training on frozen representations. Requires the local extraction cache."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from design import DATA, DRAWS, LEARN, MODELS, ROOT, SEEDS, digest, read, save

RESULTS = ROOT / "results"


def indices(deck, arm):
    extra = {"ordinary": ("clean", "clean"), "shuffle": ("sx", "sy")}.get(
        arm, ("x", "y")
    )
    return torch.tensor(
        [
            [
                row[:: (1 if k == 0 else -1)]
                for key in ("clean", "read", "use", *extra)
                for k, row in enumerate(b["views"][key])
            ]
            for b in deck
        ]
    )


def schedule(seed):
    g = np.random.default_rng(seed)
    return torch.tensor(np.stack([g.permutation(32) for _ in range(8)]).reshape(32, 8))


def objective(m, m0, arm):
    ranking = F.softplus(-m).mean()
    penalty = (m[:, 6:8] - m[:, 8:10]).square().mean()
    drift = (m[:, :6] - m0[:, :6]).square().mean()
    loss = ranking
    if arm in ("penalty", "anchor"):
        loss = loss + 0.05 * penalty
    if arm == "anchor":
        loss = loss + 0.1 * drift
    return loss, ranking, penalty, drift


def learn(dx, w0, arm, seed):
    w = torch.nn.Parameter(w0.clone())
    opt = torch.optim.AdamW([w], lr=0.001, weight_decay=0.01, foreach=False)
    m0 = dx @ w0

    def checkpoint(step):
        m = dx @ w.detach()
        losses = objective(m, m0, arm)
        return {
            "step": step,
            "train_acc": float((m > 0).double().mean()),
            "total": float(losses[0]),
            "logistic": float(losses[1]),
            "invariance_mse": float(losses[2]),
            "common_mse": float(losses[3]),
            "l2": float((w.detach() - w0).norm()),
        }

    curve = [checkpoint(0)]
    for step, idx in enumerate(schedule(seed), 1):
        opt.zero_grad(set_to_none=True)
        loss = objective(dx[idx] @ w, m0[idx], arm)[0]
        loss.backward()
        opt.step()
        if step in (4, 8, 16, 24, 32):
            curve.append(checkpoint(step))
    return w.detach(), curve


def train(name):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    d = read()
    path = Path(os.environ["TMP4"]) / (name + ".pt")
    meta = json.loads((RESULTS / (name + "_native.json")).read_text())
    assert digest(path) == meta["cache_sha"]
    cache = torch.load(path, map_location="cpu", weights_only=True)
    assert cache["data"] == digest(DATA) == meta["data"]
    h, w0 = cache["hidden"].double(), cache["original"].double()
    assert h.shape == (len(d["pairs"]), len(w0))
    records = [{"arm": "base", "draw": None, "seed": None}]
    weights = [w0]
    for arm in LEARN:
        for draw in DRAWS:
            deck = d["train"][str(draw)]
            i = indices(deck, arm)
            assert i.shape == (32, 10, 2)
            dx = h[i[:, :, 0]] - h[i[:, :, 1]]
            for seed in SEEDS:
                w, curve = learn(dx, w0, arm, seed)
                records.append(
                    {
                        "arm": arm,
                        "draw": draw,
                        "seed": seed,
                        "curve": curve,
                        "unique": len(i[:, :, 0].unique()),
                    }
                )
                weights.append(w)
        print(name, arm, "complete", flush=True)
    mat = torch.stack(weights)
    scores = h @ mat.T
    assert torch.isfinite(scores).all()
    path = RESULTS / (name + "_fits.npz")
    np.savez_compressed(
        path, scores=scores.T.contiguous().numpy(), updates=(mat - w0).numpy()
    )
    save(
        RESULTS / (name + "_fits.json"),
        {
            "name": name,
            "runs": records,
            "code": digest(__file__),
            "archive": digest(path),
            "data": digest(DATA),
            "cache": meta["cache_sha"],
            "torch": torch.__version__,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=MODELS)
    train(p.parse_args().name)
