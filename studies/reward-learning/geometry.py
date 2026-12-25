"""Mechanistic diagnostic using only training examples to define the removed direction."""

import numpy as np

from design import DRAWS, save
from fitting import OUT, cached, panel, tr
from statistics_e3 import measure, summary, table


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def rows(draw, arm):
    return np.array(
        [p for group in tr[str(draw)][arm] for block in group for p in block]
    )


def directions(f, draw):
    pairs, other = [rows(draw, k) for k in ("operand", "swap")]
    assert np.array_equal(pairs[:, 0], other[:, 0])
    ix = pairs[:, 1] != other[:, 1]
    assert ix.sum() == 80
    v = (f[pairs[ix, 1]] - f[other[ix, 1]]).mean(0)
    # At w=0 the common positive and common negative examples cancel.
    g = lambda menu: 0.5 * (f[menu[:, 1]] - f[menu[:, 0]]).mean(0)
    diff = g(pairs) - g(other)
    if not np.allclose(v / 8, diff, atol=1e-10):
        raise ValueError("Gradient identity")
    evals = f[panel.numpy()[:48]]

    def avoid(j, k):
        return (
            evals[:, k, :, 0]
            - evals[:, k, :, 1]
            - evals[:, j, :, 0]
            + evals[:, j, :, 1]
        ).mean((0, 1)) / 2

    return v, avoid(1, 2), avoid(3, 4)


def scores(f, w):
    a = f[:1536] @ w.T
    return a.T.reshape(-1, 64, 6, 2, 2)


def experiment():
    metrics = []
    details = []
    raw = {}
    for name in ("small", "sky"):
        x = cached(name)
        for c, readout in enumerate(("digit", "end")):
            f = x["states"][:, c].numpy().astype("float64")
            for draw in DRAWS:
                v, m, h = directions(f, draw)
                u = unit(v)
                line = {
                    "model": name,
                    "readout": readout,
                    "draw": draw,
                    "operand_norm": np.linalg.norm(v),
                    "cos_avoidance_update_exact": unit(-v) @ unit(m),
                    "cos_avoidance_update_shifted": unit(-v) @ unit(h),
                    "zero_gradient_exact": -v @ m / 8,
                    "zero_gradient_shifted": -v @ h / 8,
                }
                details.append(line)
                if name != "sky" or readout != "end":
                    continue
                w = x["original"].numpy().astype("float64")
                direction = unit(w)
                alpha = direction @ u
                z = np.random.default_rng(8200 + draw).normal(size=(128, len(w)))
                z -= np.outer(z @ direction, direction)
                controls = alpha * direction + np.sqrt(1 - alpha**2) * unit(z)
                uall = np.vstack([u, controls])
                removed = (uall @ w)[:, None] * uall
                assert np.allclose(np.linalg.norm(removed, axis=1), abs(u @ w))
                ws = np.vstack([w, w - removed])
                pred = scores(f, ws)
                a = summary(measure(pred))
                raw[str(draw)] = {
                    "original": pred[0].tolist(),
                    "projected": pred[1].tolist(),
                    "head_cosine": float(alpha),
                    "native_margin_component": float((w @ u) * (u @ m)),
                    "shifted_margin_component": float((w @ u) * (u @ h)),
                }
                for j in range(130):
                    metrics.append(
                        {
                            "draw": draw,
                            "type": (
                                "original"
                                if j == 0
                                else "projected"
                                if j == 1
                                else "control"
                            ),
                            "index": j,
                            "abs_cosine": abs(alpha),
                            "removed_fraction_squared": 0.0 if j == 0 else alpha**2,
                            **{k: v[j] for k, v in a.items()},
                        }
                    )
    save(OUT / "projection.json", raw)
    table("projection.csv", metrics)
    table("feature_alignment.csv", details)
    print("Checked projection and 384 matched random controls")


if __name__ == "__main__":
    experiment()
