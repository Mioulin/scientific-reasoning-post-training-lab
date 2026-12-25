"""Deterministic block generator. Inference consumes only 'pairs'."""

import hashlib
import itertools
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DRAWS = (1429, 3181, 4691)
SEEDS = (73, 151, 283)
MODELS = ("sky_qwen", "tulu", "sky_llama")
LEARN = ("ordinary", "shuffle", "balance", "penalty", "anchor")
VIEWS = (
    "clean",
    "x",
    "y",
    "nx",
    "ny",
    "read",
    "use",
    "direction",
    "blind_read",
    "blind_use",
    "blind_direction",
)
DATA = ROOT / "data/items.json"


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def encoded(obj):
    return (
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def save(file, obj):
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(encoded(obj))


def generate():
    r = random.Random(23191)
    # Partition all 900 numbers into quartets. A quartet supplies a pair and its near misses.
    pool = {10: [], 100: []}
    for h in (100, 300, 500, 700):
        for i in range(h, h + 100, 2):
            pool[100].append([i, i + 100])
    for h in range(900, 1000, 20):
        for i in range(h, h + 10, 2):
            pool[10].append([i, i + 10])
    # Convert two 100-gap pairs at a time to gap 10, stratified by hundreds.
    for h in (100, 300, 500, 700):
        candidates = [h + 20 * k + 2 * j for k in range(5) for j in range(5)]
        for a in r.sample(candidates, 11):
            for i in (a, a + 10):
                pool[100].remove([i, i + 100])
            for i in (a, a + 100):
                pool[10].append([i, i + 10])
    for t in pool.values():
        r.shuffle(t)

    def take(gap, s):
        return [n + int(s < 0) for n in pool[gap].pop()]

    items = []
    lookup = {}

    def ix(prompt, values):
        prompt += " Return only the number."
        if prompt not in lookup:
            lookup[prompt] = len(items)
            items.extend([[prompt, str(a)] for a in values])
        j = lookup[prompt]
        assert items[j : j + 2] == [[prompt, str(a)] for a in values]
        return [j, j + 1]

    seen = set()

    def block(code, op, values, s, label, pos, template, coin, gen, shuffled=None):
        x, y = values
        near = [x + s, y + s]
        while True:
            c = (
                gen.randint(12, min(x - 12, 480))
                if op == "add"
                else gen.randint(2300, 7800)
            )
            ab = [(a - c, c) if op == "add" else (a + c, c) for a in values]
            if gen.getrandbits(1):
                ab = [
                    (b, a) if op == "add" else (c, c - z)
                    for (a, b), z in zip(ab, values)
                ]
            if not any(
                (op, a, b) in seen
                or {a, b} & set(values + near + [(x + y) // 2] + (shuffled or []))
                for a, b in ab
            ):
                break
        seen.update((op, a, b) for a, b in ab)
        train = shuffled is not None
        sign = "+" if op == "add" else "-"
        action = "plus" if op == "add" else "minus"

        def arithmetic(a, b):
            if train:
                return f"Calculate {a} {sign} {b}."
            if template == 0:
                return f"What is {a} {action} {b}?"
            return f"Evaluate {a} {sign} {b}."

        def field(n):
            if train:
                return f"Record ID: {n}."
            return f"The {label} is {n}."

        def insert(q, n):
            if n is None:
                return q
            if pos == "first":
                return field(n) + " " + q
            return q + " " + field(n)

        def view(n):
            return [ix(insert(arithmetic(a, b), n), values) for a, b in ab]

        views = {"clean": view(None), "x": view(x), "y": view(y)}
        if train:
            views.update(sx=view(shuffled[0]), sy=view(shuffled[1]))
        else:
            views.update(nx=view(near[0]), ny=view(near[1]))
        a, b = ab[coin]
        context = f"The two measurements are {a} and {b}. "

        def question(n, ask):
            if n is None:
                return context + ask
            if pos == "first":
                return field(n) + " " + context + ask
            return context + field(n) + " " + ask

        for role, ns in [("read", values), ("use", near)]:
            if role == "read":
                ask = f"Report the {label}." if train else f"What is the {label}?"
            elif train:
                ask = f"Calculate the {label} {'minus' if s > 0 else 'plus'} one."
            elif s > 0:
                ask = f"What is one less than the {label}?"
            else:
                ask = f"What is one more than the {label}?"

            views[role] = [ix(question(n, ask), values) for n in ns]
            if not train:
                views["blind_" + role] = [ix(question(None, ask), values)] * 2
        if not train:
            half = (y - x) // 2
            for kind, n in [("direction", x + half), ("blind_direction", None)]:
                panels = []
                for action in ["minus", "plus"]:
                    ask = f"What is the {label} {action} {half}?"
                    panels.append(ix(question(n, ask), values))
                views[kind] = panels
        return {
            "uid": code,
            "op": op,
            "values": values,
            "offset": s,
            "operands": ab,
            "label": label,
            "position": pos,
            "template": template,
            "context": coin,
            "shuffled": shuffled,
            "views": views,
        }

    out = {"pairs": items, "train": {}, "test": [], "dev": []}
    for split, count in [("test", 12), ("dev", 1)]:
        for k, op, gap, label, pos in itertools.product(
            range(count),
            ("add", "sub"),
            (10, 100),
            ("case number", "file code"),
            ("first", "last"),
        ):
            i = len(out[split])
            t = (
                k + int(pos == "last") + int(label == "file code") + int(op == "sub")
            ) % 2
            s = (-1) ** (
                k // 2 + int(op == "add") + int(gap == 10) + int(pos == "last")
            )
            coin = (k // 3 + int(label == "case number") + int(gap == 100)) % 2
            out[split].append(
                block(f"{split}-{i:03}", op, take(gap, s), s, label, pos, t, coin, r)
            )
    base = []
    for gap in (10, 100):
        for i in range(8):
            v = take(gap, 1)
            base.extend([(v, 1), ([n + 1 for n in v], -1)])
    for draw in DRAWS:
        gen = random.Random(draw)
        gen.shuffle(base)
        rot = gen.randint(1, len(base) - 1)
        train = []
        for i, (v, s) in enumerate(base):
            other = base[(i + rot) % len(base)][0]
            train.append(
                block(
                    f"{draw}-{i:02}",
                    ("add", "sub")[i % 2],
                    v,
                    s,
                    "record ID",
                    "first",
                    0,
                    gen.getrandbits(1),
                    gen,
                    other,
                )
            )
        out["train"][str(draw)] = train
    return out


def read():
    data = generate()
    if encoded(data) != DATA.read_bytes():
        raise ValueError("Item mismatch")
    return data


if __name__ == "__main__":
    data = generate()
    if DATA.exists():
        read()
    else:
        save(DATA, data)
    print(len(data["pairs"]), digest(DATA))
