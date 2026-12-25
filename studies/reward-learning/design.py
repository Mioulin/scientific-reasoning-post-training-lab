"""Study inputs. Each preference contains [user text, chosen, rejected]."""

import hashlib
import itertools
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DRAWS = (3109, 4823, 7159)
SEEDS = (113, 227, 349)
ARMS = (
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
VIEWS = ("clean", "x", "y", "nx", "ny", "retrieve")


def digest(path):
    with open(path, "rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def encoded(x):
    return (
        json.dumps(x, separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n"
    ).encode()


def save(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    b = encoded(obj)
    if path.exists() and path.read_bytes() != b:
        raise ValueError("Refusing to change " + str(path))
    t = path.with_suffix(".partial")
    t.write_bytes(b)
    t.replace(path)


def user(stem):
    return stem + " Return only the number."


def field(stem, label, pos, z):
    text = f"{label}: {z}."
    return user((text + " " + stem) if pos == "before" else (stem + " " + text))


def retrieve(label, pos, z):
    return field("Report the " + label.lower() + ".", label, pos, z)


def operands(x, y, r, side, template=0):
    fixed = r.randrange(2100, 7801)

    def fmt(v):
        a, b = (fixed, fixed - v) if side else (fixed + v, fixed)
        return f"What is {a} minus {b}?" if template else f"Calculate {a} - {b}."

    return [fmt(x), fmt(y)]


def evaluation():
    r = random.Random(4072026)
    avail = set(range(100, 1000))
    data = []
    for split, k in [("test", 3), ("dev", 1)]:
        for rep, g, label, pos, t in itertools.product(
            range(k),
            (10, 100),
            ("Record ID", "Batch code"),
            ("before", "after"),
            range(2),
        ):
            side = (rep + (g == 10) + (label == "Record ID") + t) % 2
            s = (-1) ** (rep + t + (pos == "after") + (g == 100))
            x = r.choice(sorted(z for z in avail if {z + g, z + s, z + s + g} <= avail))
            y = x + g
            avail -= {x, y, x + s, y + s}
            stems = operands(x, y, r, side, t)
            views = {
                "clean": list(map(user, stems)),
                "retrieve": [retrieve(label, pos, z) for z in (x, y)],
            }
            for key, num in zip(
                ("x", "y", "nx", "ny"), (x, y, x + s, y + s), strict=True
            ):
                views[key] = [field(q, label, pos, num) for q in stems]
            data.append(
                {
                    "uid": f"{split}-{len(data):03}",
                    "split": split,
                    "gap": g,
                    "values": [x, y],
                    "offset": s,
                    "label": label,
                    "position": pos,
                    "template": t,
                    "views": views,
                }
            )
    return data, avail


def draw(seed, pool):
    r = random.Random(seed)
    remaining = set(pool)
    groups = []
    for batch in range(4):
        blocks = []
        for j in range(20):
            special = j < 5
            g = r.choice([10, 20, 50, 100])
            s = r.choice([-1, 1])
            possible = sorted(
                z
                for z in remaining
                if z + g in remaining
                and (not special or {z + s, z + g + s} <= remaining)
            )
            x = r.choice(possible)
            y = x + g
            remaining -= {x, y}
            if special:
                remaining -= {x + s, y + s}
            q = operands(x, y, r, (j + batch) % 2)
            b = {"values": [x, y], "clean": list(map(user, q)), "slot": j}
            if special:
                pos = ["before", "after"][(batch + j // 2) % 2]
                b["position"] = pos
                b["offset"] = s
                b["fields"] = {
                    str(z): [field(stem, "Record ID", pos, z) for stem in q]
                    for z in (x, y, x + s, y + s)
                }
                b["copy"] = [retrieve("Record ID", pos, z) for z in (x, y)]
            blocks.append(b)
        groups.append(blocks)
    triples = [
        (a, d)
        for a in sorted(pool)
        for d in (10, 20, 50, 100)
        if {a - d, a + d} <= pool and 2 * a - d > 999
    ]
    r.shuffle(triples)
    used = set()
    for blocks in groups:
        for b in blocks[:5]:
            problems = []
            for _ in range(2):
                while triples:
                    a, d = triples.pop()
                    if a not in used:
                        break
                else:
                    raise ValueError("Too few distinct operand cases")
                used.add(a)
                problems.append([a, d])
            b["operand"] = problems
    return groups


def block(b, arm):
    j = b["slot"]
    x, y = b["values"]
    if j >= 5 or arm == "plain":
        return [
            [b["clean"][i], a, v]
            for i, (a, v) in enumerate(((x, y), (y, x)))
            for _ in range(2)
        ]
    if arm == "remove0" or (arm == "remove10" and j >= 2):
        return []
    if arm == "copy25" or (arm in ("copy10", "remove10") and j < 2):
        return [
            [b["copy"][i], a, v]
            for i, (a, v) in enumerate(((x, y), (y, x)))
            for _ in range(2)
        ]
    if arm in ("operand", "swap"):
        return [
            [
                user(f"Calculate {2 * a + h} - {a + h}."),
                a,
                a + h if arm == "operand" else a - h,
            ]
            for a, d in b["operand"]
            for h in (-d, d)
        ]
    out = []
    for i, (a, v) in enumerate(((x, y), (y, x))):
        if arm == "wrong25" or (arm == "wrong10" and j < 2):
            ids = (v, v)
        elif arm == "correct25":
            ids = (a, a)
        elif arm == "balanced":
            ids = (x, y)
        elif arm in ("shift", "copy10", "wrong10"):
            ids = (x + b["offset"], y + b["offset"])
        else:
            raise ValueError(arm)
        out.extend([[b["fields"][str(z)][i], a, v] for z in ids])
    return out


def inputs():
    ev, pool = evaluation()
    groups = {str(d): draw(d, pool) for d in DRAWS}
    return {"evaluation": ev, "training": groups}


def idx(data):
    text = {}

    def add(q, a):
        return text.setdefault((q, str(a)), len(text))

    def label(q, g, b):
        return [add(q, g), add(q, b)]

    test = {
        r["uid"]: {
            k: [[add(q, z) for z in r["values"]] for q in r["views"][k]] for k in VIEWS
        }
        for r in data["evaluation"]
    }
    train = {
        d: {
            arm: [
                [[label(*t) for t in block(b, arm)] for b in batch] for batch in groups
            ]
            for arm in ARMS
        }
        for d, groups in data["training"].items()
    }
    return list(text), test, train


if __name__ == "__main__":
    data = inputs()
    save(ROOT / "data/items.json", data)
    t, ev, tr = idx(data)
    print(len(t), len(ev), len(tr), digest(ROOT / "data/items.json"))
