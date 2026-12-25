"""Deterministic paired benchmark with disjoint candidate and shifted-control sets."""

import hashlib
import itertools
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FILE = ROOT / "data" / "items.jsonl"
SEED = 2712419
TEXT = {
    "sum": (
        "A tray holds {} red and {} blue beads. How many beads are there in total?",
        "Two shipments contain {} and {} units. Find the combined quantity.",
    ),
    "difference": (
        "A tank held {} litres. After {} litres were removed, how many remained?",
        "The end count is {} and the start count is {}. Compute the increase.",
    ),
    "select": (
        "Channel A reads {} and channel B reads {}. Report channel {}.",
        "The readings are A = {} and B = {}. Which value belongs to {}?",
    ),
}
LABELS = ("Record ID", "Archive code")
POSITIONS = ("prefix", "suffix")
GAPS = (1, 2, 10, 100)


def schedule(rng):
    cells = []
    for split, reps in (("dev", 1), ("test", 2)):
        for family in TEXT:
            for g, l, p, t in itertools.product(
                range(4), range(2), range(2), range(reps)
            ):
                i = (g + l + p + t) % 2
                alt = (l + p + (g // 2) + t) % 2
                sign = 1 if (g + l + t) % 2 else -1
                if split == "test":
                    i = t
                    alt = (t + l + p + g // 2) % 2
                    sign = 1 if (t + l + g) % 2 else -1
                cross = split == "test" and (2 * l + p) == (
                    (g + list(TEXT).index(family)) % 4
                )
                cells.append((split, family, g, l, p, i, alt, sign, cross))
    rng.shuffle(cells)
    # Place the two widest gaps first to avoid exhausting valid quartets.
    cells.sort(key=lambda c: -GAPS[c[2]])
    return cells


def operands(f, x, y, side, forbid, seen, rng):
    if f == "select":
        a, b = (y, x) if side else (x, y)
        return [(a, b, "A" if a == v else "B") for v in (x, y)]
    for _ in range(400):
        if f == "sum":
            fixed = rng.randint(11, x - 11)
            pair = [
                (v - fixed, fixed) if not side else (fixed, v - fixed) for v in (x, y)
            ]
        elif side:
            fixed = rng.randint(1001 + y, 7600)
            pair = [(fixed, fixed - v) for v in (x, y)]
        else:
            fixed = rng.randint(1001, 7600)
            pair = [(fixed + v, fixed) for v in (x, y)]
        keys = {(f, *sorted(q)) for q in pair}
        if len(keys) != 2 or seen & keys:
            continue
        if any(forbid.intersection(q) for q in pair):
            continue
        if any(len(str(a)) != len(str(b)) for a, b in zip(*pair, strict=True)):
            continue
        seen.update(keys)
        return pair
    raise ValueError((x, y, f, side))


def build():
    rng = random.Random(SEED)
    plan = schedule(rng)
    pool = set(range(100, 1000))
    rows = {"dev": [], "test": []}
    seen = set()
    for split, f, g, l, p, i, side, sign, cross in plan:
        d = GAPS[g]
        delta = sign * (2 if d == 1 else 1)
        possible = [
            v for v in sorted(pool) if {v + d, v + delta, v + delta + d} <= pool
        ]
        if not possible:
            raise ValueError((len(pool), d, delta))
        x = rng.choice(possible)
        y = x + d
        numbers = {x, y, x + delta, y + delta}
        pool -= numbers
        args = operands(f, x, y, side, numbers, seen, rng)
        rows[split].append(
            {
                "split": split,
                "family": f,
                "values": [x, y],
                "near": [x + delta, y + delta],
                "gap": d,
                "label": LABELS[l],
                "position": POSITIONS[p],
                "template": i,
                "questions": [TEXT[f][i].format(*a) for a in args],
                "crossed": cross,
            }
        )
    for split, items in rows.items():
        rng.shuffle(items)
        for j, row in enumerate(items):
            yield {"id": f"{split}-{j:03d}", **row}


def payload():
    return "".join(
        json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in build()
    ).encode()


if __name__ == "__main__":
    buf = payload()
    if FILE.exists() and FILE.read_bytes() != buf:
        raise FileExistsError("Changed generator or data")
    FILE.parent.mkdir(exist_ok=True)
    FILE.write_bytes(buf)
    print(hashlib.sha256(buf).hexdigest())
