"""Post hoc transition counts and optimistic limits of damping each scalar update."""

import argparse

import numpy as np

from analyse import load, writecsv
from design import LEARN, MODELS, read

STATES = ("away", "towards", "stable_correct", "stable_error", "tie")


def states(d):
    # block x question x assignment. Positive means the smaller candidate wins.
    a, b = d[..., 0], d[..., 1]
    gold = np.array([1, -1])
    conditions = [
        (a < 0) & (b > 0),
        (a > 0) & (b < 0),
        (a * gold > 0) & (b * gold > 0),
        (a * gold < 0) & (b * gold < 0),
        (a == 0) | (b == 0),
    ]
    assert (np.sum(conditions, axis=0) == 1).all()
    return np.argmax(conditions, axis=0)


def envelope(base, updated):
    delta = updated - base
    nz = delta != 0
    roots = -base[nz] / delta[nz]
    cuts = np.unique(np.r_[0.0, roots[(roots > 0) & (roots < 1)], 1.0])
    xs = np.r_[0.0, (cuts[1:] + cuts[:-1]) / 2, 1.0]
    y = base[None] + xs[:, None, None, None] * delta[None]
    y[-1] = updated
    state = states(y)
    unstable = ~np.isin(state, (2, 3))
    instability = unstable.mean((1, 2))
    complete = (state == 2).all(-1).mean(-1)
    return {
        "regions": len(cuts) - 1,
        "min_instability": instability.min(),
        "max_complete": complete.max(),
        "start_instability": instability[0],
        "end_instability": instability[-1],
        "start_complete": complete[0],
        "end_complete": complete[-1],
    }


def run(names):
    d = read()
    idx = np.array([[b["views"][k] for k in ("x", "y")] for b in d["test"]])
    envelopes = []
    flows = []
    for name in names:
        s, runs, _, _ = load(name, d)
        obs = s[:, idx]
        diff = (obs[..., 0] - obs[..., 1]).transpose(0, 1, 3, 2)
        codes = states(diff)
        for arm in LEARN:
            fits = [i for i, r in enumerate(runs) if r["arm"] == arm]
            matrix = np.bincount(
                (codes[0] * 5 + codes[fits]).ravel(), minlength=25
            ).reshape(5, 5)
            assert matrix.sum() == 9 * 384
            for i, src in enumerate(STATES):
                for j, tgt in enumerate(STATES):
                    count = matrix[i, j]
                    flows.append(
                        {
                            "model": name,
                            "arm": arm,
                            "before": src,
                            "after": tgt,
                            "count": count,
                            "share": count / matrix.sum(),
                            "conditional": count / matrix[i].sum()
                            if matrix[i].sum()
                            else "",
                        }
                    )
            for j in fits:
                r = runs[j]
                envelopes.append(
                    {
                        "model": name,
                        "arm": arm,
                        "draw": r["draw"],
                        "seed": r["seed"],
                        **envelope(diff[0], diff[j]),
                    }
                )
            print(
                name,
                arm,
                "avoid to follow | all, conditional",
                *(
                    f"{100 * x:.2f}"
                    for x in [
                        matrix[0, 1] / matrix.sum(),
                        matrix[0, 1] / matrix[0].sum(),
                    ]
                ),
                "lowest instability, highest complete among nine",
                *(
                    f"{100 * x:.2f}"
                    for x in [
                        min(z["min_instability"] for z in envelopes[-9:]),
                        max(z["max_complete"] for z in envelopes[-9:]),
                    ]
                ),
            )
    if tuple(names) == MODELS:
        writecsv("damping", envelopes)
        writecsv("transitions", flows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--only", choices=MODELS)
    a = p.parse_args()
    run([a.only] if a.only else MODELS)
