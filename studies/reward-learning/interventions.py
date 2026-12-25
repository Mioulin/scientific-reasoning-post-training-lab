"""Extension of the original readout intervention with feature-space controls."""

import sys

import numpy as np
import torch

from design import DRAWS, digest, save
from fitting import CACHE, OUT, cached
from geometry import directions, rows, scores, unit
from statistics_e3 import load, measure, summary

NAMES = ("sky", "tulu", "sky_llama")


def get_model(name):
    if name == "sky":
        x = cached("sky")
        return x["states"][:, 1].numpy().astype(float), x["original"].numpy().astype(
            float
        )
    path = CACHE / (name + "_extension.pt")
    info = load(OUT / "features" / (name + ".json"))
    if digest(path) != info["cache_sha"]:
        raise ValueError("Cache mismatch")
    x = torch.load(path, map_location="cpu", weights_only=True)
    inds = set(x["indices"])
    if not set(range(1536)) <= inds:
        raise ValueError("Missing eval")
    for d in DRAWS:
        a, b = rows(d, "operand"), rows(d, "swap")
        mask = a[:, 1] != b[:, 1]
        if not set(np.concatenate([a[mask, 1], b[mask, 1]])) <= inds:
            raise ValueError("Missing foils")
    return x["hidden"].float().numpy().astype(float), x["original"].numpy().astype(
        float
    )


def project(name):
    features, w = get_model(name)
    res = {}
    for d in DRAWS:
        v, m, h = directions(features, d)
        pairs, other = rows(d, "operand"), rows(d, "swap")
        ix = pairs[:, 1] != other[:, 1]
        dif = (
            (features[pairs[ix, 1]] - features[other[ix, 1]]).reshape(40, 2, -1).mean(1)
        )
        assert np.allclose(dif.mean(0), v)
        u = unit(v)
        direction = unit(w)
        alpha = direction @ u
        z = np.random.default_rng(8200 + d).normal(size=(128, len(w)))
        signed = np.random.default_rng(82000 + d).choice(
            [-1.0, 1.0], size=(128, 40)
        ) @ (dif - v)
        zs = np.vstack([z, signed])
        zs -= np.outer(zs @ direction, direction)
        controls = alpha * direction + np.sqrt(1 - alpha**2) * unit(zs)
        uall = np.vstack([u, controls])
        removed = (uall @ w)[:, None] * uall
        if not np.allclose(np.linalg.norm(removed, axis=1), abs(u @ w)):
            raise ValueError("Control alignment")
        ws = np.vstack([w, w - removed])
        pred = scores(features, ws)
        if name == "sky":
            old = load(OUT / "projection.json")[str(d)]
            for j, key in enumerate(("original", "projected")):
                if not np.allclose(old[key], pred[j], atol=1e-8):
                    raise ValueError("Inconsistent projection")
        metrics = summary(measure(pred))
        # Control outcomes are archived in full, with per-example logits for the actual intervention.
        res[str(d)] = {
            "original": pred[0].tolist(),
            "projected": pred[1].tolist(),
            "cosine": float(alpha),
            "cos_update_exact": float(unit(-v) @ unit(m)),
            "cos_update_shifted": float(unit(-v) @ unit(h)),
            "margin_removed": float((w @ u) * (u @ m)),
            "shifted_margin_removed": float((w @ u) * (u @ h)),
            "control_measures": {k: val[2:].tolist() for k, val in metrics.items()},
        }
    save(OUT / "interventions" / (name + ".json"), res)


if __name__ == "__main__":
    for name in sys.argv[1:] or NAMES:
        project(name)
