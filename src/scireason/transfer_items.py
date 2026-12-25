"""Held-out numerical pairs with the same candidate displayed in two different contexts."""

import random
from collections import Counter

from .pair_design import ROOT, settings, sha
from .pairs import FAMILIES, GAPS, TEXT, encode, operands
from .pairs_verify import _answer
from .tag_items import TAG_FILE, generate_tags, values

FILE = ROOT / "transfer_items.jsonl"
SEED = 60713


def views(r):
    """Plain, prefix x, prefix y, suffix x, suffix y. Gold answers stay fixed."""
    yield list(r["questions"])
    for v in r["values"]:
        yield [f"Record ID {v}. " + q for q in r["questions"]]
    for v in r["values"]:
        yield [q + f" Sample code {v}." for q in r["questions"]]


def _remaining():
    _, main = settings()
    tags = list(generate_tags())
    if TAG_FILE.read_bytes() != encode(tags):
        raise ValueError("Unexpected tag stimuli")
    pool = set(range(250, 950))
    seen = set()
    for row in main + tags:
        x, y = row["values"]
        pool.difference_update((x, y, row["foil"]))
        if row["split"] != "tag":
            pool.discard(2 * x - y)
        for q in row["questions"]:
            key = row["family"], *sorted(values(q))
            if key in seen:
                raise ValueError("Repeated historical operands")
            seen.add(key)
    if len(pool) != 124:
        raise ValueError("Unexpected candidate pool")
    return pool, seen


def generate_transfer():
    rng = random.Random(SEED)
    pool, seen = _remaining()
    plan = [(d, alt) for d in GAPS for alt in (0, 1) for _ in range(4)]
    rng.shuffle(plan)
    for block, (gap, alt) in enumerate(plan):
        x = rng.choice([v for v in sorted(pool) if v + gap in pool])
        y = x + gap
        pool.difference_update((x, y))
        for f in FAMILIES:
            targets = ({x}, {y}) if f in ("lookup", "maximum") else (set(), set())
            for _ in range(500):
                pair = operands(f, x, y, alt, rng)
                keys = {(f, *sorted(p)) for p in pair}
                if keys & seen or len(keys) != 2 or min(map(max, pair)) < 200:
                    continue
                if any(len(str(a)) != len(str(b)) for a, b in zip(*pair, strict=True)):
                    continue
                if any(set(p) & {x, y} != wanted for p, wanted in zip(pair, targets, strict=True)):
                    continue
                seen.update(keys)
                break
            else:
                raise ValueError((block, f))
            yield {
                "id": f"transfer-{block:03d}-{f}",
                "split": "transfer",
                "block": block,
                "family": f,
                "questions": [TEXT[f][0].format(*p) for p in pair],
                "values": [x, y],
            }


def verify_transfer(rows):
    """Check the rendered prompts and assignment independently of sampling order."""
    pool, seen = _remaining()
    blocks, cells, strata, sides = {}, set(), Counter(), {}
    for r in rows:
        if set(r) != {"id", "split", "block", "family", "values", "questions"}:
            raise ValueError("Unexpected schema")
        b, f = r["block"], r["family"]
        if (b, f) in cells or b not in range(32) or f not in FAMILIES:
            raise ValueError("Bad or duplicate block/family")
        if r["split"] != "transfer" or r["id"] != f"transfer-{b:03d}-{f}":
            raise ValueError("Unexpected ID")
        cells.add((b, f))
        x, y = r["values"]
        if b not in blocks:
            if not {x, y} <= pool or y - x not in GAPS:
                raise ValueError("Reused or invalid candidates")
            pool.difference_update((x, y))
            blocks[b] = (x, y)
        if blocks[b] != (x, y):
            raise ValueError("Mismatched candidates within block")
        left, right = map(values, r["questions"])
        changed = [i for i, (a, c) in enumerate(zip(left, right, strict=True)) if a != c]
        if len(changed) != 1 or len(str(left[changed[0]])) != len(str(right[changed[0]])):
            raise ValueError("Expected one changed operand at fixed width")
        if f != "lookup" and sides.setdefault(b, changed[0]) != changed[0]:
            raise ValueError("Inconsistent operand position")
        if f == "rate":
            strata[y - x, changed[0]] += 1
        for q, args, target in zip(r["questions"], (left, right), (x, y), strict=True):
            if TEXT[f][0].format(*args) != q or _answer(f, args) != target:
                raise ValueError("Unexpected prompt or answer")
            key = f, *sorted(args)
            if key in seen or max(args) < 200:
                raise ValueError("Overlapping operands")
            seen.add(key)
            expected = {target} if f in ("lookup", "maximum") else set()
            if set(args) & {x, y} != expected:
                raise ValueError("Unexpected candidate literal")
    if len(cells) != 192 or strata != {(d, a): 4 for d in GAPS for a in (0, 1)}:
        raise ValueError("Incomplete or unbalanced transfer set")
    return {"blocks": len(blocks), "pairs": len(cells), "new_candidates": 124 - len(pool)}


if __name__ == "__main__":
    rows = list(generate_transfer())
    print(verify_transfer(rows))
    payload = encode(rows)
    if FILE.exists():
        if FILE.read_bytes() != payload:
            raise ValueError("Refusing to overwrite changed transfer stimuli")
    else:
        FILE.write_bytes(payload)
    print(sha(FILE), FILE)
