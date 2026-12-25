"""Exploratory follow-up v1. Separate from the primary benchmark lock."""

import itertools
import json
import random

from lock import ROOT, check, sha
from render import pair_inputs
from verify_items import load

MATCHED = ROOT / "data/matched.jsonl"
ARMS = ("sum3", "difference3", "difference4", "select")
FAMILIES = ("sum", "difference", "difference", "select")
GAPS = (10, 20, 100, 200)
LOCK = ROOT / "data/matched_lock.json"


def new_blocks():
    check()
    pool = set(range(202, 899))
    for row in load():
        pool.difference_update(row["values"] + row["near"])
    # Seed chosen for feasibility of a disjoint assignment, before inference.
    rng = random.Random(2)
    cells = list(itertools.product(range(4), GAPS, (-1, 1)))
    rng.shuffle(cells)
    pairs = []
    for lp, g, s in cells:
        x = rng.choice(sorted(t for t in pool if {t + g, t + s, t + g + s} <= pool))
        y = x + g
        pool -= {x, y, x + s, y + s}
        pairs.append((lp, x, y, s))
    for i, (lp, x, y, s) in enumerate(pairs):
        possible = [
            b
            for b in range(100, min(x - 100, 999 - y) + 1)
            if not {b, x - b, y - b, x + b, y + b} & {x, y, x + s, y + s}
        ]
        if not possible:
            raise ValueError("operand")
        b = rng.choice(possible)
        swap = (lp + GAPS.index(y - x) + (s > 0)) % 2
        a1, a2 = (x, y) if not swap else (y, x)
        questions = {k: [] for k in ARMS}
        for v in (x, y):
            questions["sum3"].append(f"Calculate {v - b} + {b}.")
            questions["difference3"].append(f"Calculate {v + b} - {b}.")
            questions["difference4"].append(f"Calculate {v + b + 1000} - {b + 1000}.")
            ch = "A" if v == a1 else "B"
            questions["select"].append(f"A = {a1}, B = {a2}. Give the value of {ch}.")
        yield {
            "id": f"match-{i:02d}",
            "split": "test",
            "values": [x, y],
            "near": [x + s, y + s],
            "label": ["Record ID", "Archive code"][lp // 2],
            "position": ["prefix", "suffix"][lp % 2],
            "gap": y - x,
            "crossed": False,
            "questions": questions,
        }


def items_by_arm(rows):
    return {
        a: [{**r, "family": f, "questions": r["questions"][a]} for r in rows]
        for a, f in zip(ARMS, FAMILIES, strict=True)
    }


def inputs(rows):
    for a, items in items_by_arm(rows).items():
        for key, question, answer in pair_inputs(items, "test"):
            yield (a, *key), question, answer


def payload():
    return "".join(
        json.dumps(row, sort_keys=True) + "\n" for row in new_blocks()
    ).encode()


def expected():
    return {
        f: sha(ROOT / f)
        for f in (
            "matched.py",
            "matched_plan.md",
            "data/matched.jsonl",
            "data/lock.json",
            "analyze.py",
            "score.py",
            "run_matched.py",
            "matched_stats.py",
            "data/models.json",
        )
    }


def frozen():
    check()
    if expected() != json.loads(LOCK.read_text()) or MATCHED.read_bytes() != payload():
        raise ValueError("Matched study lock")
    return sha(LOCK)


if __name__ == "__main__":
    data = payload()
    if MATCHED.exists() and MATCHED.read_bytes() != data:
        raise ValueError("Study already exists")
    MATCHED.write_bytes(data)
    print(sha(MATCHED))
