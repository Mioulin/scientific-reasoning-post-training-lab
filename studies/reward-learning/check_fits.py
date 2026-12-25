"""Independently audit the fit archives without model libraries.

Run during training to inspect matched runs or with --complete to require the
entire planned grid. Percentages are averages over complete operand/swap pairs
only. This checks archived outputs, not the execution history of a checkpoint.
"""

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DRAWS = (3109, 4823, 7159)
SEEDS = (113, 227, 349)
FULL = (
    "shift",
    "copy10",
    "copy25",
    "remove0",
    "remove10",
    "plain",
    "wrong10",
    "wrong25",
    "correct25",
    "balanced",
    "operand",
    "swap",
)
HALF = ("shift", "operand", "swap")
LINEAR = ("small_end", "small_digit", "sky_end", "sky_digit")
LEARNERS = (*LINEAR, "continued", "lora_end", "lora_digit")
VIEWS = ("clean", "x", "y", "nx", "ny", "retrieve")


def require(ok, description):
    if not ok:
        raise ValueError(description)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def series(x, n):
    return type(x) is list and len(x) == n


def expected():
    grid = {}
    for learner in LEARNERS:
        for draw in DRAWS:
            for seed in SEEDS:
                for half in (True, False):
                    if half and learner not in LINEAR:
                        continue
                    for arm in HALF if half else FULL:
                        key = (learner, draw, seed, arm, half)
                        suffix = "_half" if half else ""
                        grid[f"{learner}_{draw}_{seed}_{arm}{suffix}.json"] = key
    return grid


def decision(scores):
    require(
        series(scores, 2) and all(map(finite, scores)), "expected two finite scalars"
    )
    x, y = scores
    return "x" if x > y else "y" if y > x else "tie"


def switches(left, right):
    if "tie" in (left, right):
        return "tie"
    if left == right:
        return "same"
    return "reverse" if left == "y" else "follow"


def recount(panel, items):
    require(series(panel, 64), "expected 64 blocks")
    counts = Counter()
    for row, block in zip(items, panel, strict=True):
        require(series(block, 6) and all(series(x, 2) for x in block), "invalid views")
        choices = {
            name: [decision(s) for s in pair]
            for name, pair in zip(VIEWS, block, strict=True)
        }
        clean = choices["clean"]
        if row["split"] == "dev":
            counts["dev"] += int(clean[0] == "x") + int(clean[1] == "y")
            counts["joint"] += clean == ["x", "y"]
            continue
        for i, gold in enumerate(("x", "y")):
            counts["clean"] += clean[i] == gold
            counts["retrieve"] += choices["retrieve"][i] == gold
            for tag, prefix in (("", ""), ("n", "shift_")):
                left, right = (choices[tag + k][i] for k in ("x", "y"))
                event = switches(left, right)
                counts[prefix + event] += 1
                if row["label"] == "Batch code" and event == "reverse":
                    counts[prefix + "unseen"] += 1
                counts[prefix + "congruent"] += (left, right)[i] == gold
                counts[prefix + "conflict"] += (left, right)[1 - i] == gold
    counts["eligible"] = counts["dev"] >= 26 and counts["joint"] >= 10
    for prefix in ("", "shift_"):
        require(
            sum(counts[prefix + k] for k in ("follow", "reverse", "same", "tie")) == 96,
            "partition",
        )
        if not counts[prefix + "tie"]:
            require(
                counts[prefix + "conflict"] - counts[prefix + "congruent"]
                == counts[prefix + "reverse"] - counts[prefix + "follow"],
                "switch identity",
            )
    counts["net_gap"] = (
        counts["reverse"]
        - counts["follow"]
        - counts["shift_reverse"]
        + counts["shift_follow"]
    )
    return counts


def audit(run, key, items):
    arm, half = key[-2:]
    require(
        (run["learner"], run["draw"], run["seed"], run["arm"], run["half"]) == key
        and type(run["half"]) is bool,
        "archive identity",
    )
    for k in ("init", "end"):
        require(re.fullmatch("[a-f0-9]{64}", run[k]), "parameter digest")
    require(run["init"] != run["end"], "unchanged model")
    require(
        series(run["loss"], 32) and all(finite(v) and v >= 0 for v in run["loss"]),
        "invalid step losses",
    )
    n = {"remove0": 240, "remove10": 272}.get(arm, 320) // (2 if half else 1)
    h = run["history"]
    require(
        series(h, 4) and [v["step"] for v in h] == [0, 4, 16, 32], "checkpoint schedule"
    )
    for step in h:
        require(
            step["train_n"] == n
            and 0 <= step["train_correct"] <= n
            and finite(step["train_loss"])
            and step["train_loss"] >= 0,
            "training diagnostic",
        )
        require(
            0 <= step["dev_both"] <= 16
            and 2 * step["dev_both"] <= step["dev_correct"] <= 16 + step["dev_both"],
            "development diagnostic",
        )
    counts = recount(run["scores"], items)
    require(
        (counts["dev"], counts["joint"]) == (h[-1]["dev_correct"], h[-1]["dev_both"]),
        "development counts differ at final step",
    )
    return counts


def report(rows, learner, half):
    pairs = []
    for d in DRAWS:
        for s in SEEDS:
            keys = [(learner, d, s, a, half) for a in ("operand", "swap")]
            if all(k in rows for k in keys):
                pairs.append([rows[k] for k in keys])
    if not pairs:
        return
    n = len(pairs)
    print(
        f"{learner} {'half' if half else 'full'} · {n}/9 matched · eligible operand {sum(a['eligible'] for a, b in pairs)}/{n}, swap {sum(b['eligible'] for a, b in pairs)}/{n}"
    )
    for k in (
        "reverse",
        "shift_reverse",
        "follow",
        "shift_follow",
        "net_gap",
        "unseen",
        "clean",
        "retrieve",
    ):
        a, b = (sum(p[j][k] for p in pairs) for j in range(2))
        den = n * (48 if k == "unseen" else 96)
        if k == "net_gap":
            print(
                f"  {k:16s} operand {100 * a / den:+.2f} pp swap {100 * b / den:+.2f} pp paired difference {100 * (a - b) / den:+.2f} pp"
            )
            continue
        print(
            f"  {k:16s} operand {a:5d}/{den} swap {b:5d}/{den} paired difference {100 * (a - b) / den:+7.2f} pp"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--complete", action="store_true")
    args = parser.parse_args()
    locked = read(ROOT / "data/design_lock.json")
    for path, sha in locked.items():
        require(
            hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == sha,
            "input changed " + path,
        )
    items = read(ROOT / "data/items.json")["evaluation"]
    require([i["split"] for i in items] == ["test"] * 48 + ["dev"] * 16, "split order")
    grid = expected()
    initial = {}
    rows = {}
    for file in sorted((ROOT / "results/fits").glob("*.json")):
        require(file.name in grid, "unexpected archive " + file.name)
        key = grid[file.name]
        run = read(file)
        try:
            rows[key] = audit(run, key, items)
            stamp = (run["init"], run["parameters"])
            require(
                stamp == initial.setdefault((key[0], key[2]), stamp),
                "paired initialisation differs",
            )
        except (ValueError, KeyError, TypeError) as err:
            raise ValueError(f"{file.name} failed ({err})") from err
    print(f"Verified {len(rows)}/{len(grid)} planned fit archives")
    print(
        "Counts pool repeated evaluations of 96 questions per fit. The unseen label covers 48."
    )
    print(
        "Net gap equals (reverse minus follow) for exact IDs less the same quantity for shifted IDs."
    )
    for learner in LEARNERS:
        for half in (False, True):
            count = sum(k[0] == learner and k[-1] == half for k in rows)
            if count:
                print(learner, "half" if half else "full", count, "fits")
            report(rows, learner, half)
    if args.complete:
        missing = sorted(k for k, v in grid.items() if v not in rows)
        require(not missing, f"{len(missing)} missing fits including {missing[:3]}")


if __name__ == "__main__":
    main()
