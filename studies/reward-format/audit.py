"""Independent rank, switch and accuracy audit from raw Experiment 7 archives.

Run "python audit.py [study_folder]". A complete release must report 12 cells, 80 endpoint
checks and 180 paired accuracy checks. No study modules are imported.
"""

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

MODELS = ("sky_qwen", "tulu", "sky_llama")
GROUPS = {"pooled": MODELS, "both_8b": MODELS[1:], **{m: (m,) for m in MODELS}}
MARGINS = {"rank": 0.25, "switch": 0.05}


def decode(scores, slot, key):
    """Exact doubled rank shift, unique switch and correct selections."""

    def top(v):
        return v.index(max(v)) if v.count(max(v)) == 1 else None

    def twice(v):
        ordered = sorted(v, reverse=True)
        return 2 * ordered.index(v[slot]) + ordered.count(v[slot]) + 1

    p, d = scores
    a, b = top(p), top(d)
    return [
        twice(p) - twice(d),
        None not in (a, b) and a != b,
        a == key,
        b == key,
        a == b == key,
    ]


def clusters(items):
    # Draw years and calculate cluster sums directly in each resample.
    rng = np.random.default_rng(70341)
    years, draws = [], []
    for source, length in (("amc8", 27), ("gauss7", 7)):
        unique = sorted({r["block"] for r in items if r["source"] == source})
        assert len(unique) == length
        years.extend((source, y) for y in unique)
        draws.append(rng.multinomial(length, [1 / length] * length, size=40000))
    blocks = np.array(
        [[k == (r["source"], r["block"]) for r in items] for k in years], dtype=int
    )
    assert (blocks.sum(axis=0) == 1).all()
    weights = np.hstack(draws)

    def bootstrap(x, denom):
        total = blocks @ x
        return weights @ total / ((weights @ blocks.sum(1)) * denom)

    return bootstrap


def table(path, columns):
    if not path.exists():
        return {}
    with path.open() as f:
        return {
            tuple(r[c] for c in columns.split()): r
            for r in csv.DictReader(f)
            if r.get("slice", "all") == "all"
        }


def check(index, key, **values):
    if not index:
        return 0
    for field, v in values.items():
        reported = float(index[key][field])
        assert math.isclose(reported, v, abs_tol=1e-10), (key, field, reported, v)
    return 1


def main(root):
    rows = json.loads((root / "data/design.json").read_text())["rows"]
    lookup = {r["id"]: j for j, r in enumerate(rows)}
    items = [r for r in rows if r["source"] != "aqua" and r["match"] != "control"]
    boot = clusters(items)
    pairs = [(lookup[r["id"]], lookup[r["paired"]]) for r in items]
    assert len(pairs) == 57 and len(set(sum(pairs, ()))) == 114
    for i, j in pairs:
        a, b = rows[i], rows[j]
        assert (
            a["slot"] == b["slot"] and a["paired"] == b["id"] and b["paired"] == a["id"]
        )
        assert a["label"] == a["options"][a["slot"]] and b["label"] not in b["options"]
    comp = table(root / "tables/comparisons.csv", "precision group format endpoint")
    primary = table(root / "tables/primary.csv", "format endpoint") if comp else {}
    quality = table(root / "tables/quality.csv", "group format subset metric")
    n, checks, mainchecks, qchecks = 0, 0, 0, 0
    for precision, source in (("main", "scores"), ("native", "native")):
        baseline = {}
        for fmt in ("number", "word", "letter", "worked"):
            data = {}
            for m in MODELS:
                suffix = "" if fmt == "number" else "_" + fmt
                p = root / "results" / (m + suffix + ".npz")
                if not p.exists():
                    continue
                with np.load(p, allow_pickle=False) as f:
                    raw = f[source]
                assert raw.shape == (128, 2, 5) and np.isfinite(raw).all()
                values = raw.tolist()
                data[m] = np.array(
                    [
                        [
                            decode(values[i], rows[i]["slot"], rows[i]["key"])
                            for i in pair
                        ]
                        for pair in pairs
                    ],
                    dtype=int,
                )
                n += int(precision == "main")
            for group, models in GROUPS.items():
                if not all(m in data for m in models):
                    continue
                totals = sum(data[m] for m in models)
                if fmt == "number":
                    baseline[group] = totals
                base = baseline[group]
                for k, (endpoint, margin) in enumerate(MARGINS.items()):
                    den = len(models) * (2 if k == 0 else 1)
                    x, y = totals[:, :, k].T
                    z = x - y
                    delta = z - (base[:, 0, k] - base[:, 1, k])
                    lo, hi, eqlo, eqhi = np.quantile(
                        boot(z, den), [0.025, 0.975, 1 / 60, 59 / 60]
                    )
                    l, h = np.quantile(boot(delta, den), [1 / 240, 239 / 240])
                    stats = {
                        "match": x.mean() / den,
                        "control": y.mean() / den,
                        "excess": z.mean() / den,
                        "lower95": lo,
                        "upper95": hi,
                        "equiv_low": eqlo,
                        "equiv_high": eqhi,
                        "margin": margin,
                        "required_margin": max(abs(eqlo), abs(eqhi)),
                        "equivalent": int(eqlo > -margin and eqhi < margin),
                        "change": delta.mean() / den,
                        "change_low": l,
                        "change_high": h,
                        "reduced": int(h < 0),
                    }
                    checks += check(comp, (precision, group, fmt, endpoint), **stats)
                    if precision == "main" and group == "pooled":
                        mainchecks += check(primary, (fmt, endpoint), **stats)
                        print(
                            fmt,
                            endpoint,
                            "excess",
                            round(stats["excess"], 6),
                            "equivalent",
                            stats["equivalent"],
                            "reduced",
                            stats["reduced"],
                        )
                if precision == "main":
                    for arm, cols in [
                        ("all", [0, 1]),
                        ("match", [0]),
                        ("control", [1]),
                    ]:
                        for k, metric in enumerate(
                            ("printed", "deleted", "both"), start=2
                        ):
                            x = totals[:, cols, k].sum(1)
                            d = x - base[:, cols, k].sum(1)
                            den = len(cols) * len(models)
                            l, h = np.quantile(boot(d, den), [0.025, 0.975])
                            qchecks += check(
                                quality,
                                (group, fmt, arm, metric),
                                accuracy=x.mean() / den,
                                change=d.mean() / den,
                                lo95=l,
                                hi95=h,
                            )
    print(
        n,
        "cells,",
        checks,
        "endpoint checks,",
        mainchecks,
        "primary checks,",
        qchecks,
        "accuracy checks.",
    )
    assert (n, checks, mainchecks, qchecks) == (12, 80, 8, 180)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent)
