"""Retrospective random readout diagnostic, conditional on the frozen states."""

import numpy as np

from fitting import cached
from statistics_e3 import table


def directional_probabilities(a, b):
    # A uniform orientation on the two-dimensional span falls in the
    # negative/positive wedge for an angular fraction theta/(2*pi).
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    if np.any(denom == 0):
        raise ValueError("A zero vector creates unavoidable ties")
    cos = np.sum(a * b, axis=1) / denom
    return np.arccos(np.clip(cos, -1, 1)) / (2 * np.pi)


def main():
    rows = []
    for name in ("small", "sky"):
        states = cached(name)["states"].numpy().astype(float)
        for col, position in enumerate(("digit", "end")):
            f = states[:1152, col].reshape(48, 6, 2, 2, -1)
            for label, v in [("exact", 1), ("shifted", 3)]:
                first, second = [
                    (f[:, k, :, 0] - f[:, k, :, 1]).reshape(96, -1) for k in (v, v + 1)
                ]
                p = directional_probabilities(first, second)
                rng = np.random.default_rng(192824)
                w = rng.normal(size=(4096, first.shape[-1])).astype("float32")
                x = w @ first.astype("float32").T
                y = w @ second.astype("float32").T
                r = ((x < 0) & (y > 0)).mean(1)
                rows.append(
                    {
                        "backbone": name,
                        "position": position,
                        "field": label,
                        "expected_reverse": p.mean(),
                        "expected_follow": p.mean(),
                        "simulated_mean": r.mean(),
                        "simulated_sd": r.std(ddof=1),
                        "simulated_p025": np.quantile(r, 0.025),
                        "simulated_p975": np.quantile(r, 0.975),
                    }
                )
    table("random_readout.csv", rows)


if __name__ == "__main__":
    main()
