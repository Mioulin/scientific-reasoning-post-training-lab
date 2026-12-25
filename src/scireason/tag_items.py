"""Fresh diagnostic stimuli for an irrelevant-number intervention."""

import random
import re

from .pair_design import ROOT, settings, sha
from .pairs import FAMILIES, GAPS, TEXT, encode, operands

TAG_FILE = ROOT / "tag_items.jsonl"


def values(question):
    return tuple(int(v) for v in re.findall("[0-9]+", question))


def prompts(row):
    x, y = row["values"]
    for label in (None, row["foil"], x, y):
        yield [(f"Record ID {label}. " if label is not None else "") + q for q in row["questions"]]


def generate_tags():
    _, items = settings()
    rng = random.Random(62971)
    pool = set(range(250, 950))
    seen = set()
    for r in items:
        x, y = r["values"]
        pool.difference_update([2 * x - y, x, y, r["foil"]])
        seen.update((r["family"], *sorted(values(q))) for q in r["questions"])
    plan = [(d, side) for d in GAPS for side in (0, 1) for _ in range(4)]
    rng.shuffle(plan)
    for block, (d, alt) in enumerate(plan):
        x = rng.choice([n for n in sorted(pool) if n + d in pool])
        y = x + d
        pool.difference_update([x, y])
        z = rng.choice(sorted(pool))
        pool.remove(z)
        for f in FAMILIES:
            for _ in range(500):
                pair = operands(f, x, y, alt, rng)
                keys = {(f, *sorted(p)) for p in pair}
                if keys & seen or len(keys) != 2 or min(max(p) for p in pair) < 200:
                    continue
                if not all(len(str(a)) == len(str(b)) for a, b in zip(*pair, strict=True)):
                    continue
                expected = ({x}, {y}) if f in ("lookup", "maximum") else (set(), set())
                if any(set(p) & {x, y, z} != g for p, g in zip(pair, expected, strict=True)):
                    continue
                seen.update(keys)
                break
            else:
                raise ValueError((block, f))
            q, p = [[form.format(*v) for v in pair] for form in TEXT[f]]
            yield {
                "id": f"tag-{block:03d}-{f}",
                "block": block,
                "family": f,
                "values": [x, y],
                "foil": z,
                "questions": q,
                "paraphrases": p,
                "split": "tag",
            }


if __name__ == "__main__":
    payload = encode(generate_tags())
    if TAG_FILE.exists() and TAG_FILE.read_bytes() != payload:
        raise ValueError("Changed stimuli")
    TAG_FILE.write_bytes(payload)
    print(sha(TAG_FILE))
