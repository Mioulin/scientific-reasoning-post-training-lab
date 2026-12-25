"""Balanced numerical intervention blocks. All ground truth is integer and exact."""

import hashlib
import json
import random
from pathlib import Path

ROOT = Path("experiments/pairs")
SIZES = {"train": 48, "dev": 8, "test": 64}
FAMILIES = ("rate", "difference", "mean", "lookup", "sum", "maximum")
GAPS = (1, 3, 7, 13)
SEED = 271828
TEXT = {
    "rate": (
        "A counter recorded {} events in {} seconds. Give the rate in Hz.",
        "Over the observation, {} spikes occurred during {} seconds. How many per second?",
    ),
    "difference": (
        "Final reading {} units, initial reading {} units. Find final minus initial.",
        "The instrument now reads {} and previously read {}. Report the signed increase.",
    ),
    "mean": (
        "Measurements were {} and {}. Give their arithmetic mean.",
        "The two replicate readings are {} and {}. What is their equally weighted average?",
    ),
    "lookup": (
        "The instrument displayed {} units. Report the displayed number.",
        "A counter reads {}. Copy this count exactly.",
    ),
    "sum": (
        "Separate samples contain {} and {} particles. Give the total count.",
        "There were {} events before the break and {} afterwards. How many in all?",
    ),
    "maximum": (
        "Two channels read {} and {}. Report the higher value.",
        "Readings were {} and {}. What was the maximum?",
    ),
}


def operands(family, x, y, alternate, rng):
    """Each intervention changes just one number at a fixed text width."""
    if family == "rate":
        # Both mechanisms use a multiplier, so count and duration have similar magnitudes.
        k = rng.randint(3, 9)
        if alternate:
            return [(k * x * y, k * y), (k * x * y, k * x)]
        t = k * rng.randint(240, 840)
        return [(t * x, t), (t * y, t)]
    if family == "difference":
        b = rng.randint(1100, 7900)
        return [(b + x, b), (b + x, b + x - y)] if alternate else [(b + x, b), (b + y, b)]
    if family == "lookup":
        return [(x,), (y,)]
    b = rng.randint(40, x - 40)
    if family == "mean":
        b = x + rng.choice((-1, 1)) * rng.randint(30, 140)
        pairs = [(2 * x - b, b), (2 * y - b, b)]
    elif family == "sum":
        pairs = [(x - b, b), (y - b, b)]
    elif family == "maximum":
        pairs = [(x, b), (y, b)]
    else:
        raise ValueError(family)
    return [r[::-1] for r in pairs] if alternate else pairs


def generate():
    rng = random.Random(SEED)
    numbers = set(range(250, 950))
    seen = set()
    for split, n in SIZES.items():
        families = FAMILIES if split == "test" else FAMILIES[:4]
        plan = [(d, alt) for d in GAPS for alt in (0, 1) for _ in range(n // 8)]
        rng.shuffle(plan)
        for block, (d, alt) in enumerate(plan):
            feasible = [
                x for x in sorted(numbers) if x - d in numbers and x + d in numbers and x + 2 * d in numbers
            ]
            if not feasible:
                raise RuntimeError("Insufficient unused answers")
            x = rng.choice(feasible)
            y, z = x + d, x + 2 * d
            numbers.difference_update({x - d, x, y, z})
            for f in families:
                for _ in range(500):
                    pair = operands(f, x, y, alt, rng)
                    keys = {(f, *sorted(p)) for p in pair}
                    if (
                        len(keys) == 2
                        and not keys & seen
                        and all(len(str(a)) == len(str(b)) for a, b in zip(*pair))
                        and all(max(p) >= 200 for p in pair)
                    ):
                        seen.update(keys)
                        break
                else:
                    raise ValueError((f, x, y))
                q, p = [[form.format(*a) for a in pair] for form in TEXT[f]]
                yield {
                    "id": f"{split}-{block:03d}-{f}",
                    "block": block,
                    "split": split,
                    "family": f,
                    "questions": q,
                    "paraphrases": p,
                    "values": [x, y],
                    "foil": z,
                }


def encode(rows):
    return "".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in rows).encode()


def save():
    ROOT.mkdir(exist_ok=True, parents=True)
    payload = encode(generate())
    path = ROOT / "items.jsonl"
    if path.exists() and path.read_bytes() != payload:
        raise ValueError("Refusing to overwrite a different dataset")
    path.write_bytes(payload)
    print(hashlib.sha256(payload).hexdigest(), path)


def read_items():
    if (ROOT / "items.jsonl").read_bytes() != encode(generate()):
        raise ValueError("Data do not match generator")
    return list(generate())


if __name__ == "__main__":
    save()
