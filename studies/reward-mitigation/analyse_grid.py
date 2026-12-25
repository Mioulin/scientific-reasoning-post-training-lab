"""Summarise the supplementary sensitivity test over intact grids."""

import json

import numpy as np

from analyse import ARMS, RESULTS, writecsv
from design import LEARN, MODELS, ROOT, digest
from grid import GRID, read_grid


def estimates(tasks, s, blind=False):
    ix = np.array([b["blind" if blind else "questions"] for b in tasks])
    y = np.array([b["gold"] for b in tasks])
    obs = s[:, ix]
    # Strictly ahead on both comparisons. Count a tied top as incorrect.
    truth = np.take_along_axis(obs, y[None, :, :, None], axis=-1)
    wins = (obs < truth).sum(-1) == 2
    assert np.array_equal(
        wins, (obs.argmax(-1) == y) & ((obs == obs.max(-1, keepdims=True)).sum(-1) == 1)
    )
    both = wins.all(-1).astype(float)
    rows = wins.mean(-1)
    if blind:
        assert not both.any() and rows.max() <= 0.5
    return wins, {
        "accuracy": rows,
        "complete": both,
        "both_fields": (wins[:, :, :2] & wins[:, :, 2:]).mean(-1),
        "both_operands": (wins[:, :, [0, 2]] & wins[:, :, [1, 3]]).mean(-1),
    }


def bootstrap(tasks):
    rng = np.random.default_rng(7943)
    w = np.zeros((20000, len(tasks)))
    for cell in range(8):
        group = tasks[cell::8]
        assert len({(t["operation"], t["gap"], t["label"]) for t in group}) == 1
        w[:, cell::8] = rng.multinomial(12, np.full(12, 1 / 12), size=len(w))
    return w / len(tasks)


def load_grid(name):
    meta = json.loads((RESULTS / (name + "_grid.json")).read_text())
    path = RESULTS / (name + "_grid.npz")
    assert meta["output"] == digest(path) and meta["data"] == digest(GRID)
    assert (
        meta["heads"] == digest(RESULTS / (name + "_fits.npz"))
        and digest(ROOT / "score_grid.py") == meta["code"]
    )
    with np.load(path, allow_pickle=False) as f:
        s = f["scores"]
        n = f["native"][None, :]
    assert (
        s.shape == (46, 1728)
        and n.shape == (1, 1728)
        and np.isfinite(s).all()
        and np.isfinite(n).all()
    )
    runs = json.loads((RESULTS / (name + "_fits.json")).read_text())["runs"]
    return s, n, runs


def main():
    tasks = read_grid()["tasks"]
    w = bootstrap(tasks)
    rows = []
    fits = []
    for name in MODELS:
        s, n, runs = load_grid(name)
        base, ref = estimates(tasks, s[:1])
        for arm in ARMS:
            idx = (
                [i for i, r in enumerate(runs) if r["arm"] == arm]
                if arm in LEARN
                else [0]
            )
            wins, m = estimates(tasks, n if arm == "native" else s[idx], arm == "blind")
            for j, i in enumerate(idx):
                fits.append(
                    {
                        "model": name,
                        "arm": arm,
                        "draw": runs[i]["draw"],
                        "seed": runs[i]["seed"],
                        **{k: v[j].mean() for k, v in m.items()},
                    }
                )
            record = {
                "model": name,
                "arm": arm,
                "lost": (base & ~wins).mean(),
                "gained": (wins & ~base).mean(),
            }
            for k, x in m.items():
                delta = x.mean(0) - ref[k][0]
                lo, hi = np.quantile(w @ delta, [0.025, 0.975])
                record.update(
                    {
                        k: x.mean(),
                        k + "_change": delta.mean(),
                        k + "_lo": lo,
                        k + "_hi": hi,
                    }
                )
                for op in ("add", "sub"):
                    ii = [j for j, b in enumerate(tasks) if b["operation"] == op]
                    record[k + "_" + op] = x[:, ii].mean()
            rows.append(record)
            print(
                name,
                arm,
                *[
                    round(float(record[k]) * 100, 2)
                    for k in (
                        "accuracy",
                        "accuracy_change",
                        "complete",
                        "complete_change",
                        "lost",
                    )
                ],
            )
    writecsv("grid", rows)
    writecsv("grid_fits", fits)


if __name__ == "__main__":
    main()
