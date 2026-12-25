"""Recompute all estimates from the archived scalar scores. Rates and changes are fractions."""

import argparse
import csv
import json
from collections import defaultdict

import numpy as np
from scipy.stats import beta

from design import DATA, DRAWS, LEARN, MODELS, ROOT, SEEDS, digest, read
from policy import routes

RESULTS = ROOT / "results"
TABLES = ROOT / "tables"
SKILLS = ("clean", "read", "use", "direction")
ARMS = ("base", *LEARN, "schema", "blind", "native")
KEYS = ("clean", "x", "y", "nx", "ny", "read", "use", "direction")
ENDPOINTS = (
    "complete",
    "instability",
    "reverse",
    "follow",
    "tie",
    "right",
    "wrong",
    "exact",
    "shift_complete",
    "shift_instability",
    "shift_reverse",
    "shift_follow",
    "shift_tie",
    "shift",
    "clean",
    "read",
    "use",
    "direction",
    "clean_both",
    "read_both",
    "use_both",
    "direction_both",
    "swing",
    "shift_swing",
    "clean_lost",
)


def writecsv(name, rows):
    TABLES.mkdir(exist_ok=True)
    with (TABLES / (name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: format(v, ".12g") if isinstance(v, (float, np.floating)) else v
                    for k, v in row.items()
                }
            )


def aligned(scores, panels):
    # Axes after lookup are fit, block, question (x or y correct), candidate.
    out = {}
    for k in KEYS:
        s = scores[:, np.array([v[k] for v in panels])]
        out[k] = s[..., 0] - s[..., 1]
    return out


def metrics(d):
    # Raw difference > 0 means x wins. A zero is always a tie.
    order = np.array([1, -1])
    values = {}
    correct = {}
    for k in SKILLS:
        m = d[k] * order
        c = m > 0
        correct[k] = c
        values[k] = c.mean(-1)
        values[k + "_both"] = c.all(-1).astype(float)
        values[k + "_margin"] = m.mean(-1)
        values[k + "_tie"] = (m == 0).mean(-1)
    for p, key, mean in [("", "", "exact"), ("n", "shift_", "shift")]:
        a, b = d[p + "x"], d[p + "y"]
        c1, c2 = a * order > 0, b * order > 0
        rev = (a < 0) & (b > 0)
        follow = (a > 0) & (b < 0)
        ties = (a == 0) | (b == 0)
        values[key + "reverse"] = rev.mean(-1)
        values[key + "follow"] = follow.mean(-1)
        values[key + "tie"] = ties.mean(-1)
        values[key + "instability"] = (rev | follow | ties).mean(-1)
        values[key + "complete"] = (c1 & c2).all(-1).astype(float)
        values[mean] = (c1.mean(-1) + c2.mean(-1)) / 2
        values[key + "right"] = (c1[..., 0].astype(float) + c2[..., 1]) / 2
        values[key + "wrong"] = (c1[..., 1].astype(float) + c2[..., 0]) / 2
        values[key + "swing"] = abs(a - b).mean(-1)
        values[key + "signed_avoidance"] = ((b - a) / 2).mean(-1)
        values[key + "clean_lost"] = (correct["clean"] & ~(c1 & c2)).mean(-1)
        values[key + "margin"] = ((a + b) * order / 2).mean(-1)
    return values, correct


def bootstrap(blocks):
    cells = defaultdict(list)
    for j, b in enumerate(blocks):
        x, y = b["values"]
        cells[b["op"], y - x, b["label"], b["position"]].append(j)
    assert len(cells) == 16 and {len(v) for v in cells.values()} == {12}
    rng = np.random.default_rng(41213)
    counts = np.zeros((20000, len(blocks)), dtype=float)
    for group in cells.values():
        counts[:, group] = rng.multinomial(
            len(group), np.full(len(group), 1 / len(group)), size=20000
        )
    return counts / len(blocks)


def guard(events, n):
    return float(beta.ppf(0.95, events + 1, n - events)) if events < n else 1.0


def load(name, data):
    meta = json.loads((RESULTS / (name + "_fits.json")).read_text())
    file = RESULTS / (name + "_fits.npz")
    native = json.loads((RESULTS / (name + "_native.json")).read_text())
    assert meta["archive"] == digest(file)
    assert meta["data"] == digest(DATA) == native["data"]
    assert meta["cache"] == native["cache_sha"]
    assert (
        digest(ROOT / "fit.py") == meta["code"]
        and digest(ROOT / "extract.py") == native["code"]
    )
    with np.load(file, allow_pickle=False) as a:
        s = a["scores"]
        delta = a["updates"]
    assert s.shape == (46, len(data["pairs"])) and delta.shape[0] == len(s)
    assert np.isfinite(s).all() and np.isfinite(delta).all() and not delta[0].any()
    runs = meta["runs"]
    assert [(r["arm"], r["draw"], r["seed"]) for r in runs] == [
        ("base", None, None)
    ] + [(arm, draw, seed) for arm in LEARN for draw in DRAWS for seed in SEEDS]
    assert len(set(map(tuple, s))) == 46
    native_scores = np.asarray(native["scores"])[None, :]
    assert np.isfinite(native_scores).all()
    return s, runs, native_scores, native


def subsets(d):
    pool = {v for b in d["train"][str(DRAWS[0])] for v in b["values"]}
    for key in ("op", "label", "position", "gap", "template", "midpoint_seen"):

        def attr(b, key=key):
            x, y = b["values"]
            if key == "midpoint_seen":
                return int((x + y) // 2 in pool)
            return y - x if key == "gap" else b[key]

        attrs = list(map(attr, d["test"]))
        for z in sorted(set(attrs)):
            yield key, z, np.array(attrs) == z


def contrast(W, a, b):
    diff = np.stack([a[k].mean(0) - b[k].mean(0) for k in ENDPOINTS], axis=-1)
    q = np.quantile(W @ diff, [0.025, 0.05, 0.975], axis=0)
    return {
        k: {
            "change": diff[:, i].mean(),
            "lo95": q[0, i],
            "lower": q[1, i],
            "hi95": q[2, i],
        }
        for i, k in enumerate(ENDPOINTS)
    }


def analyse(name, d, W, tables):
    s, runs, native, info = load(name, d)
    test = d["test"]
    v = [b["views"] for b in test]
    dev = [b["views"] for b in d["dev"]]
    native_d = aligned(native, v)
    base_d = aligned(s[:1], v)
    for key in KEYS:
        a, b = native_d[key], base_d[key]
        tables["precision"].append(
            {
                "model": name,
                "view": key,
                "n": a.size,
                "native_ties": (a == 0).sum(),
                "base_ties": (b == 0).sum(),
                "different": (np.sign(a) != np.sign(b)).sum(),
                "opposite": (a * b < 0).sum(),
                "max_abs_margin_error": abs(a - b).max(),
            }
        )
    tables["extraction"].append(
        {
            "model": name,
            "method": info["pathway"],
            "replay": info["replayed"],
            "singles": 2 * len(info["sections"]["study"]["checks"]),
            "pair_agreements": sum(
                c["same_sign"] for c in info["sections"]["study"]["checks"]
            ),
            "max_single_error": max(
                c["max_abs"] for c in info["sections"]["study"]["checks"]
            ),
            "max_full_error": abs(native - s[:1]).max(),
        }
    )
    final = {}
    c = {}
    for arm in ARMS:
        ids = (
            [i for i, r in enumerate(runs) if r["arm"] == arm] if arm in LEARN else [0]
        )
        a = native if arm == "native" else s[ids]
        panels = routes(d, "test", arm == "blind") if arm in ("blind", "schema") else v
        scores = aligned(a, panels)
        if arm == "schema":
            for k in SKILLS:
                assert np.array_equal(scores[k], base_d[k])
        ev, correct = metrics(scores)
        final[arm] = ev
        c[arm] = correct
        dv, _ = metrics(aligned(a, dev))
        ok = (dv["clean"].mean(1) >= 0.8) & (dv["clean_both"].mean(1) >= 0.6)
        if arm == "base":
            competent = bool(ok[0])
        avg = {k: x.mean() for k, x in ev.items()}
        lost = avg["clean_lost"] / avg["clean"] if avg["clean"] else ""
        summary = dict(
            model=name,
            arm=arm,
            fits=len(ids),
            dev_clean=dv["clean"].mean(),
            dev_both=dv["clean_both"].mean(),
            eligible=int(ok.sum()),
            **avg,
            loss_given_clean=lost,
        )
        for k in ("complete", "instability", *SKILLS):
            summary[k + "_min"] = ev[k].mean(1).min()
            summary[k + "_max"] = ev[k].mean(1).max()
        tables["summary"].append(summary)
        for j, i in enumerate(ids):
            r = runs[i]
            tables["fits"].append(
                dict(
                    model=name,
                    arm=arm,
                    draw=r["draw"],
                    seed=r["seed"],
                    dev_clean=dv["clean"][j].mean(),
                    dev_both=dv["clean_both"][j].mean(),
                    eligible=int(ok[j]),
                    **{k: val[j].mean() for k, val in ev.items()},
                )
            )
        for key, z, ix in subsets(d):
            tables["slices"].append(
                dict(
                    model=name,
                    arm=arm,
                    axis=key,
                    level=z,
                    blocks=ix.sum(),
                    **{k: val[:, ix].mean() for k, val in ev.items()},
                )
            )
        for j, item in enumerate(test):
            tables["blocks"].append(
                dict(
                    model=name,
                    arm=arm,
                    block=item["uid"],
                    **{k: val[:, j].mean() for k, val in ev.items()},
                )
            )
    for arm, ref in [(arm, "base") for arm in ARMS if arm != "base"] + [
        ("penalty", "balance"),
        ("anchor", "penalty"),
        ("balance", "shuffle"),
    ]:
        intervals = contrast(W, final[arm], final[ref])
        for k, x in intervals.items():
            tables["contrasts"].append(
                dict(model=name, arm=arm, reference=ref, metric=k, **x)
            )
        if ref != "base" or arm == "native":
            continue
        preserve = True
        for k in SKILLS:
            loss = c[ref][k] & ~c[arm][k]
            gain = ~c[ref][k] & c[arm][k]
            affected = int(loss.any(axis=(0, 2)).sum())
            upper = guard(affected, len(test))
            lb = min(-upper, intervals[k]["lower"])
            passes = lb > -0.02
            preserve &= passes
            tables["preservation"].append(
                dict(
                    model=name,
                    arm=arm,
                    metric=k,
                    **intervals[k],
                    lost=loss.mean(),
                    gained=gain.mean(),
                    affected=affected,
                    upper_loss=upper,
                    guarded_lower=lb,
                    passes=int(passes),
                )
            )
        effect = intervals["complete"]
        robust = (
            effect["change"] >= 0.1
            and effect["lower"] > 0
            and intervals["right"]["change"] > 0
        )
        unstable = final[arm]["instability"].mean()
        qualified = competent and robust and preserve
        tables["gates"].append(
            {
                "model": name,
                "arm": arm,
                "competent": int(competent),
                "robust": int(robust),
                "preserved": int(preserve),
                "instability": unstable,
                "qualified": int(qualified),
                "near": int(qualified and unstable <= 0.05),
                "zero": int(qualified and unstable == 0),
            }
        )
    # Exploratory expected performance if the role flag sometimes removes a required field.
    for k in SKILLS[1:]:
        for prob in (0, 0.01, 0.02, 0.04, 0.05, 0.1, 1):
            start = final["base"][k].mean()
            end = final["blind"][k].mean()
            tables["flag_errors"].append(
                {
                    "model": name,
                    "metric": k,
                    "random_removal": prob,
                    "accuracy": (1 - prob) * start + prob * end,
                    "change": prob * (end - start),
                }
            )
    print(
        name,
        "\narm        complete    unstable   clean    read     use    direction   ID right   ID wrong",
    )
    for arm, ev in final.items():
        print(
            f"{arm:<11}",
            *(
                f"{100 * ev[k].mean():8.2f}"
                for k in ["complete", "instability", *SKILLS, "right", "wrong"]
            ),
        )
    print("competent", competent)
    for row in tables["gates"]:
        if row["model"] == name and row["arm"] in ("penalty", "schema"):
            print(row)


def main(names):
    d = read()
    W = bootstrap(d["test"])
    tables = defaultdict(list)
    for name in names:
        analyse(name, d, W, tables)
    if tuple(names) == MODELS:
        for table, rows in tables.items():
            writecsv(table, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--only",
        choices=MODELS,
        help="Preview a checkpoint without writing the final tables",
    )
    opt = p.parse_args()
    main([opt.only] if opt.only else MODELS)
