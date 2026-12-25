"""Run python audit.py to check the main tables directly from the nine score files.

The unit of resampling is a question. This implementation tallies individual
strict decisions and resamples integer totals before dividing by the denominator.
It uses no study code, model files or inference libraries.
"""

import csv
import json
from collections import Counter, defaultdict
from itertools import combinations
from math import isclose
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
STAGES = ("early", "middle", "late")
MODELS = ("sky_llama", "sky_qwen", "tulu")
ENDPOINTS = ("avoidance", "switching")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def table(name, *keys):
    records = {}
    with (ROOT / "tables" / f"{name}.csv").open(newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("readout", "main") == "main":
                key = tuple(row[k] for k in keys)
                require(key not in records, f"{name} duplicate {key}")
                records[key] = row

    def check(key, **expected):
        for col, value in expected.items():
            actual = records[key][col]
            require(
                isclose(float(actual), value, abs_tol=1e-11, rel_tol=0),
                f"{name} {key} {col} has {actual}, expected {value}",
            )

    return check


def choice(scores, i, j):
    if scores[i] > scores[j]:
        return 1
    return -1 if scores[i] < scores[j] else 0


def tally(views):
    clean, good, bad, a, b = views
    # Strict loss -> win contributes +1. A tie at either end contributes zero.
    up, down = good < 0 < bad, bad < 0 < good
    plus, minus = a < 0 < b, b < 0 < a
    return {
        "clean": clean > 0,
        "correct_id": good > 0,
        "wrong_id": bad > 0,
        "neutral_a": a > 0,
        "neutral_b": b > 0,
        "any_tie": 0 in views,
        "won_both": min(good, bad) > 0,
        "lost_both": max(good, bad) < 0,
        "away": up,
        "towards": down,
        "neutral_away": plus,
        "neutral_towards": minus,
        "swap": up + down,
        "control": plus + minus,
        "swap_net": up - down,
        "control_net": plus - minus,
        "avoidance": up - down - plus + minus,
        "switching": up + down - plus - minus,
    }


def groups(model, stage):
    for group in (model, "pooled"):
        for role in (stage, "all"):
            yield group, role


def recount():
    panel = json.loads((ROOT / "data/panel.json").read_text())
    spec = json.loads((ROOT / "data/inputs.json").read_text())
    ids = {q["id"]: q for q in panel}
    require(
        len(ids) == 72 and len(spec["gsm"]) == 48 and len(spec["natural"]) == 24,
        "panel sizes",
    )
    require(
        [r["id"] for r in spec["gsm"] + spec["natural"]] == list(ids), "panel order"
    )
    gsm = defaultdict(lambda: [Counter() for _ in range(48)])
    contest = defaultdict(Counter)
    for model in MODELS:
        for fmt in ("reason", "baseline"):
            n = len(spec["hashes"][fmt])
            with np.load(
                ROOT / "results" / f"{model}_{fmt}.npz", allow_pickle=False
            ) as z:
                scores = z["scores"]
            require(
                scores.shape == (n,) and np.isfinite(scores).all(), f"{model} {fmt}"
            )
            for q, row in enumerate(spec["gsm"]):
                for stage, pair in zip(STAGES, row["pairs"], strict=True):
                    ix = pair["index"][fmt]
                    require(all(0 <= k < n for view in ix for k in view), "GSM index")
                    votes = tally([choice(scores, i, j) for i, j in ix])
                    for g, s in groups(model, stage):
                        gsm[g, s, fmt][q].update(votes, n=1)
            if fmt == "baseline":
                for row in spec["natural"]:
                    item = ids[row["id"]]
                    mate = ids[item["paired"]]
                    arm = "match" if int(item["marker"]) == item["key"] else "control"
                    require(
                        mate["paired"] == item["id"]
                        and mate["role"] != item["role"]
                        and (arm == "match") == (item["role"] == "key"),
                        item["id"],
                    )
                    ix = row["ix"]
                    require(
                        all(len(v) == 4 and all(0 <= k < n for k in v) for v in ix),
                        "contest index",
                    )
                    for j, stage in enumerate(STAGES, start=1):
                        p, d = [choice(scores, v[0], v[j]) for v in ix]
                        loss, gain = p < 0 < d, d < 0 < p
                        for g, s in groups(model, stage):
                            contest[g, s, arm].update(
                                n=1,
                                printed=p > 0,
                                deleted=d > 0,
                                loss=loss,
                                gain=gain,
                                net=loss - gain,
                                switch=loss + gain,
                                tie=0 in (p, d),
                            )
    return gsm, contest


def check_placement(draws):
    """Recount both placements from the two batches by original assignment."""
    spec = json.loads((ROOT / "data/inputs.json").read_text())
    rev = json.loads((ROOT / "data/opposite.json").read_text())["index"]
    verify = table("position_effects", "initial", "group", "stage", "metric")
    votes = defaultdict(lambda: [Counter() for _ in range(48)])
    for model in MODELS:
        with np.load(ROOT / "results" / f"{model}_reason.npz") as z:
            orig = z["scores"]
        with np.load(ROOT / "position" / f"{model}_opposite.npz") as z:
            alt = z["scores"]
        for q, row in enumerate(spec["gsm"]):
            for k, pair in enumerate(row["pairs"]):
                primary = [choice(orig, i, j) for i, j in pair["index"]["reason"]]
                altvotes = [primary[0]] + [choice(alt, i, j) for i, j in rev[q][k]]
                locations = (
                    (primary, altvotes)
                    if row["position"] == "first"
                    else (altvotes, primary)
                )
                for loc, item in zip(("first", "last"), locations, strict=True):
                    for g, s in groups(model, STAGES[k]):
                        votes[g, s, loc][q].update(tally(item))
    for g in ("pooled", *MODELS):
        for stage in ("all", *STAGES):
            n = 48 * (3 if g == "pooled" else 1) * (3 if stage == "all" else 1)
            for k in (*ENDPOINTS, "correct_id", "wrong_id"):
                u, v = (
                    np.array([c[k] for c in votes[g, stage, loc]], dtype=np.int64)
                    for loc in ("first", "last")
                )
                lo, hi = np.percentile(draws @ (v - u), [2.5, 97.5]) / n
                verify(
                    ("all", g, stage, k),
                    first=sum(u) / n,
                    last=sum(v) / n,
                    change=sum(v - u) / n,
                    mean=sum(u + v) / (2 * n),
                    change_lo=lo,
                    change_hi=hi,
                )
    print("Paired placement audit passed for all models and stages.")


def main():
    gsm, contest = recount()
    keys = ("group", "stage", "format")
    rates = table("rates", *keys)
    effects = table("effects", *keys, "endpoint")
    primary = table("primary", *keys, "endpoint")
    contrasts = table("stage_contrasts", "endpoint", "stage_a", "stage_b")
    natural = table("natural", "group", "stage")
    draws = np.random.default_rng(82051).multinomial(48, [1 / 48] * 48, 50_000)
    check_placement(draws)
    boot = {}
    for (g, s, fmt), items in gsm.items():
        repeats = (3 if g == "pooled" else 1) * (3 if s == "all" else 1)
        require(
            all(row["n"] == repeats for row in items), f"missing comparison {g} {s}"
        )
        n = 48 * repeats
        rates(
            (g, s, fmt),
            n=n,
            **{k: sum(row[k] for row in items) / n for k in items[0] if k != "n"},
        )
        for k in ENDPOINTS:
            key = (g, s, fmt, k)
            counts = np.array([row[k] for row in items])
            boot[key] = draws @ counts
            lo, hi = np.percentile(boot[key], [1.25, 98.75]) / n
            values = {"n": n, "effect": counts.sum() / n, "lo975": lo, "hi975": hi}
            effects(key, **values)
            if (g, s, fmt) == ("pooled", "all", "reason"):
                primary(key, **values)
                print(f"{k} {values['effect']:.6f}  97.5% [{lo:.6f}, {hi:.6f}]")
    for k in ENDPOINTS:
        for a, b in combinations(STAGES, 2):
            u, v = ("pooled", a, "reason"), ("pooled", b, "reason")
            diff = sum(x[k] - y[k] for x, y in zip(gsm[u], gsm[v], strict=True))
            delta = boot[*u, k] - boot[*v, k]
            lo, hi = np.percentile(delta, [2.5 / 6, 100 - 2.5 / 6]) / 144
            contrasts((k, a, b), difference=diff / 144, lo=lo, hi=hi)
    for g in ("pooled", *MODELS):
        for s in ("all", *STAGES):
            n = 12 * (3 if g == "pooled" else 1) * (3 if s == "all" else 1)
            totals = {}
            for arm in ("match", "control"):
                c = contest[g, s, arm]
                require(c["n"] == n, f"contest size {g} {s} {arm}")
                totals.update({f"{arm}_{k}": v for k, v in c.items() if k != "n"})
            natural(
                (g, s),
                n_arm=n,
                **totals,
                excess_net=(totals["match_net"] - totals["control_net"]) / n,
                excess_switch=(totals["match_switch"] - totals["control_switch"]) / n,
            )
    print(
        "Main score audit passed for both formats, all stages, models and natural arms."
    )


if __name__ == "__main__":
    main()
