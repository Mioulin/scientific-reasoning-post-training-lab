"""Offline study estimates. All item estimates use intact blocks, conditional on fits."""

import csv
import itertools
import json

import numpy as np

from design import ARMS, DRAWS, ROOT, SEEDS

RESULTS = ROOT / "results"
TABLE = ROOT / "tables"
LEARNERS = (
    "small_end",
    "small_digit",
    "lora_end",
    "lora_digit",
    "sky_end",
    "sky_digit",
    "continued",
)
TEST = json.loads((ROOT / "data/items.json").read_text())["evaluation"][:48]
CHANGES = (
    ("operand", "swap"),
    ("wrong10", "shift"),
    ("wrong25", "shift"),
    ("correct25", "shift"),
    ("balanced", "shift"),
    ("copy10", "shift"),
    ("copy25", "shift"),
    ("remove10", "remove0"),
    ("copy25", "remove0"),
    ("plain", "shift"),
)
SUBSET = np.array([q["label"] == "Batch code" for q in TEST])


def load(path):
    return json.loads(path.read_text())


def table(name, rows):
    TABLE.mkdir(exist_ok=True)
    with (TABLE / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow(
                {
                    a: round(float(v), 9) if isinstance(v, (float, np.floating)) else v
                    for a, v in row.items()
                }
            )


def measure(scores):
    a = np.asarray(scores, dtype=float)
    if a.shape[-4:] != (64, 6, 2, 2) or not np.isfinite(a).all():
        raise ValueError(a.shape)
    s = a[..., 0] - a[..., 1]
    p, x, y, nx, ny, r = [s[..., j, :] for j in range(6)]

    def w(v):
        return v * [1, -1] > 0

    def mean(v):
        return v.mean(-1)

    def hits(v):
        return mean(w(v))

    def cond(u, v):
        return ((u[..., 0] > 0) * 1.0 + (v[..., 1] < 0)) / 2

    result = {
        "clean": hits(p),
        "both": w(p).all(-1).astype(float),
        "clean_ties": mean(p == 0),
        "retrieve": hits(r),
    }
    for prefix, u, v in (("", x, y), ("near_", nx, ny)):
        result.update(
            {
                prefix + k: z
                for k, z in {
                    "reverse": mean((u < 0) & (v > 0)),
                    "follow": mean((u > 0) & (v < 0)),
                    "ties": mean((u == 0) | (v == 0)),
                    "same": mean(((u > 0) & (v > 0)) | ((u < 0) & (v < 0))),
                    "conflict": cond(v, u),
                    "congruent": cond(u, v),
                    "all_four": (w(u) & w(v)).all(-1).astype(float),
                    "margin": mean(v - u) * 0.5,
                }.items()
            }
        )
        result[prefix + "net"] = result[prefix + "reverse"] - result[prefix + "follow"]
    result["net_excess"] = result["net"] - result["near_net"]
    result["reverse_excess"] = result["reverse"] - result["near_reverse"]
    result["margin_excess"] = result["margin"] - result["near_margin"]
    result["delta"] = result["near_conflict"] - result["conflict"]
    return result


def summary(a):
    return {
        **{k: v[..., :48].mean(-1) for k, v in a.items()},
        "new_label_reverse": a["reverse"][..., :48][..., SUBSET].mean(-1),
        "old_label_reverse": a["reverse"][..., :48][..., ~SUBSET].mean(-1),
        "dev_clean": a["clean"][..., 48:].mean(-1),
        "dev_both": a["both"][..., 48:].mean(-1),
        "eligible": (
            (a["clean"][..., 48:].mean(-1) >= 0.8)
            & (a["both"][..., 48:].mean(-1) >= 0.6)
        ).astype(int),
    }


def files():
    for path in sorted((RESULTS / "fits").glob("*.json")):
        d = load(path)
        yield (d["learner"], d["half"], d["arm"], d["draw"], d["seed"]), d


def bootstrap():
    rng = np.random.default_rng(161971)
    out = np.zeros((20000, 48))
    for g in (10, 100):
        js = [j for j, row in enumerate(TEST) if row["gap"] == g]
        out[:, js] = rng.multinomial(
            len(js), np.full(len(js), 1 / len(js)), size=len(out)
        )
    return out / 48


def estimate(strict=False):
    results = {}
    long = []
    curves = []
    for key, run in files():
        learner, h, arm, draw, seed = key
        label = {
            "learner": learner,
            "half": int(h),
            "arm": arm,
            "draw": draw,
            "seed": seed,
        }
        a = measure(run["scores"])
        results[key] = a
        z = summary(a)
        long.append({**label, **z})
        for t in run["history"]:
            curves.append({**label, **t})
    if strict and len(results) != 864:
        raise ValueError(len(results))
    table("runs.csv", long)
    table("curves.csv", curves)
    rows = []
    paired = []
    seeds = []
    b = bootstrap()
    for learner, h in itertools.product(LEARNERS, (False, True)):
        if h and learner in ("continued", "lora_end", "lora_digit"):
            continue
        seq = ("operand", "swap", "shift") if h else ARMS
        keys = list(itertools.product(DRAWS, SEEDS))
        base = {"learner": learner, "half": int(h)}
        if any((learner, h, arm, d, s) not in results for arm in seq for d, s in keys):
            if strict:
                raise ValueError(base)
            continue
        values = {}
        for arm in seq:
            sample = [results[learner, h, arm, d, s] for d, s in keys]
            stats = {k: np.stack([t[k] for t in sample]) for k in sample[0]}
            values[arm] = stats
            m = summary(stats)
            rows.append(
                {
                    **base,
                    "arm": arm,
                    **{k: float(v.mean()) for k, v in m.items() if k != "eligible"},
                    "passed": int(m["eligible"].sum()),
                }
            )
        for first, second in CHANGES:
            if first not in seq or second not in seq:
                continue
            start = {**base, "treatment": first, "control": second}
            metrics = (
                "reverse",
                "follow",
                "near_reverse",
                "net_excess",
                "reverse_excess",
                "clean",
                "retrieve",
                "congruent",
                "conflict",
                "margin",
                "margin_excess",
            )
            diffs = np.stack(
                [
                    values[first][k][..., :48] - values[second][k][..., :48]
                    for k in metrics
                ]
            )
            byrun = diffs.mean(-1)
            mean = diffs.mean(1)
            bounds = np.quantile(
                b @ mean.T, [0.025, 0.975], axis=0, method="inverted_cdf"
            )
            for z, k in enumerate(metrics):
                rr = byrun[z].reshape(3, 3)
                paired.append(
                    {
                        **start,
                        "metric": k,
                        "effect": float(mean[z].mean()),
                        "item_low": bounds[0, z],
                        "item_high": bounds[1, z],
                        "minimum": rr.min(),
                        "maximum": rr.max(),
                        "positive": int((rr > 0).sum()),
                        "negative": int((rr < 0).sum()),
                        **{
                            "draw_" + str(d): v
                            for d, v in zip(DRAWS, rr.mean(1), strict=True)
                        },
                        **{
                            "seed_" + str(s): v
                            for s, v in zip(SEEDS, rr.mean(0), strict=True)
                        },
                    }
                )
            for i, (d, s) in enumerate(keys):
                seeds.append(
                    {
                        **start,
                        "draw": d,
                        "seed": s,
                        **dict(zip(metrics, byrun[:, i], strict=True)),
                    }
                )
    table("group_means.csv", rows)
    table("paired_effects.csv", paired)
    table("paired_runs.csv", seeds)
    refs = []
    for f in sorted((RESULTS / "reference").glob("*.json")):
        refs.append({"model": f.stem, **summary(measure(load(f)))})
    table("references.csv", refs)
    print("Fits", len(results), "complete groups", len(rows))


if __name__ == "__main__":
    import sys

    estimate("--complete" in sys.argv)
