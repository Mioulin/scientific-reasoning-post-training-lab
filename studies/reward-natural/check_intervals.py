"""Recalculate the paired intervals directly from the archived scores.

Use integer counts, doubled midranks and totals by exposed paper year.
Each resampled year carries all matched pairs and all three checkpoints.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np


def endpoints(values, slot):
    def top(v):
        return v.index(max(v)) if v.count(max(v)) == 1 else None

    def twice_rank(v):
        return sum(2 if x > v[slot] else int(x == v[slot]) for x in v) + 1

    original, deleted = values
    a, b = top(original), top(deleted)
    return np.array(
        [
            1,
            int(None not in (a, b) and a != b),
            twice_rank(original) - twice_rank(deleted),
        ]
    )


def main(root):
    rows = json.loads((root / "data/design.json").read_text())["rows"]
    loc = {r["id"]: i for i, r in enumerate(rows)}
    models = []
    for stem in ("sky_qwen", "tulu", "sky_llama"):
        with np.load(root / "results" / f"{stem}.npz", allow_pickle=False) as archive:
            data = archive["scores"]
            assert data.shape == (128, 2, 5) and np.isfinite(data).all()
            models.append(data.tolist())
    reports = list(
        csv.DictReader((root / "tables/primary.csv").read_text().splitlines())
    )
    assert sorted(r["metric"] for r in reports) == ["rank_change", "switch"]
    rng = np.random.default_rng(60319)
    sums = np.zeros((40000, 2, 3), dtype=np.int64)
    overall = np.zeros((2, 3), dtype=np.int64)
    used = set()
    for source in ("amc8", "gauss7"):
        group = {}
        for i, r in enumerate(rows):
            if r["source"] != source or r["match"] == "control":
                continue
            j = loc[r["paired"]]
            c = rows[j]
            assert (
                c["source"] == source
                and c["paired"] == r["id"]
                and c["match"] == "control"
            )
            assert j not in used and c["slot"] == r["slot"] == r["options"].index(
                r["label"]
            )
            used.add(j)
            year = group.setdefault(r["block"], np.zeros((2, 3), dtype=np.int64))
            for m in models:
                year[0] += endpoints(m[i], r["slot"])
                year[1] += endpoints(m[j], c["slot"])
        totals = np.stack([group[y] for y in sorted(group)])
        k = len(totals)
        draws = rng.multinomial(k, [1 / k] * k, size=40000)
        sums += (draws @ totals.reshape(k, 6)).reshape(-1, 2, 3)
        overall += totals.sum(0)
        print(source, k, "exposed years,", totals[:, 0, 0].sum() // 3, "pairs")
    assert len(used) == 57 and (overall[:, 0] == 171).all()
    assert np.array_equal(sums[:, 0, 0], sums[:, 1, 0])
    for row in reports:
        assert (row["model"], row["precision"], row["selection"], row["n"]) == (
            "pooled_numeric",
            "scores",
            "all",
            "57",
        )
        col = 1 if row["metric"] == "switch" else 2
        means = overall[:, col] / (overall[:, 0] * col)
        diff = (sums[:, 0, col] - sums[:, 1, col]) / (col * sums[:, 0, 0])
        estimates = [
            *means,
            means[0] - means[1],
            *np.quantile(diff, [0.025, 0.975, 0.0125, 0.9875]),
        ]
        fields = ["exposed", "control", "diff", "lo95", "hi95", "lo975", "hi975"]
        np.testing.assert_allclose(
            estimates, [float(row[f]) for f in fields], rtol=0, atol=1e-10
        )
        print(
            row["metric"],
            "verified",
            dict(zip(fields, map(float, estimates), strict=True)),
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent)
