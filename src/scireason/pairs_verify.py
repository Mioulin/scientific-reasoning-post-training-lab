"""Independent, integer-only audit of the published paired tasks.

Run from the repository root with `python -m scireason.pairs_verify`.
No generator, inference code, model or training data is needed.
"""

import json
import re
from collections import Counter
from pathlib import Path

_FIELDS = {"id", "split", "block", "family", "questions", "paraphrases", "values", "foil"}
_GAPS = (1, 3, 7, 13)
_CORE = ("rate", "difference", "mean", "lookup")
_SIZES = {"train": 48, "dev": 8, "test": 64}
_FAMILIES = {"train": _CORE, "dev": _CORE, "test": (*_CORE, "sum", "maximum")}
# Freeze the grammar here independently of the generator. A changed operation
# ("total" instead of "mean") must fail even if the numbers survive intact.
_GRAMMAR = {
    "rate": (
        "A counter recorded # events in # seconds. Give the rate in Hz.",
        "Over the observation, # spikes occurred during # seconds. How many per second?",
    ),
    "difference": (
        "Final reading # units, initial reading # units. Find final minus initial.",
        "The instrument now reads # and previously read #. Report the signed increase.",
    ),
    "mean": (
        "Measurements were # and #. Give their arithmetic mean.",
        "The two replicate readings are # and #. What is their equally weighted average?",
    ),
    "lookup": (
        "The instrument displayed # units. Report the displayed number.",
        "A counter reads #. Copy this count exactly.",
    ),
    "sum": (
        "Separate samples contain # and # particles. Give the total count.",
        "There were # events before the break and # afterwards. How many in all?",
    ),
    "maximum": (
        "Two channels read # and #. Report the higher value.",
        "Readings were # and #. What was the maximum?",
    ),
}


def _answer(family, args):
    if family == "lookup":
        return args[0]
    a, b = args
    if family == "difference":
        return a - b
    if family == "sum":
        return a + b
    if family == "maximum":
        return max(a, b)
    numerator, denominator = (a, b) if family == "rate" else (a + b, 2)
    if not denominator or numerator % denominator:
        raise ValueError("expected an exact integer quotient")
    return numerator // denominator


def _parse(text, form):
    pattern = r"([1-9][0-9]*)".join(map(re.escape, form.split("#")))
    match = re.fullmatch(pattern, text) if isinstance(text, str) else None
    if match is None:
        raise ValueError("unexpected wording or malformed operand")
    return tuple(map(int, match.groups()))


def _audit_row(row):
    if not isinstance(row, dict) or set(row) != _FIELDS:
        raise ValueError("unexpected record schema")
    if not isinstance(row["id"], str) or not row["id"].strip():
        raise ValueError("missing pair ID")
    split, family = row["split"], row["family"]
    if not isinstance(split, str) or not isinstance(family, str) or family not in _FAMILIES.get(split, ()):
        raise ValueError("unexpected split/family")
    if type(row["block"]) is not int or not 0 <= row["block"] < _SIZES[split]:
        raise ValueError("invalid block number")
    for field in ("questions", "paraphrases", "values"):
        if not isinstance(row[field], list) or len(row[field]) != 2:
            raise ValueError(f"expected two entries in {field}")
    x, y = row["values"]
    z = row["foil"]
    if any(type(v) is not int or not 200 <= v <= 999 for v in (x, y, z)):
        raise ValueError("candidates must be three-digit integers")
    if y - x not in _GAPS or z - y != y - x:
        raise ValueError("invalid candidate ordering or foil spacing")

    original, alternate = row["questions"], row["paraphrases"]
    form, other_form = _GRAMMAR[family]
    operands = []
    for q, alt, target in zip(original, alternate, (x, y), strict=True):
        args = _parse(q, form)
        if _parse(alt, other_form) != args:
            raise ValueError("paraphrase changes the operands")
        if _answer(family, args) != target:
            raise ValueError("oracle mismatch")
        # In synthetic-v2, program-v1 and the 72-pair pilot, rate, difference and
        # mean prompts used only operands below 200. The other families are new.
        if max(args) < 200:
            raise ValueError("no operand outside the historical range")
        operands.append(args)
    left, right = operands
    if sum(a != b for a, b in zip(left, right, strict=True)) != 1:
        raise ValueError("expected exactly one changed operand")
    if any(len(str(a)) != len(str(b)) for a, b in zip(left, right, strict=True)):
        raise ValueError("operand width changed")
    return operands


def verify(rows: list[dict]) -> dict:
    """Validate a full release. Reject malformed, incomplete or overlapping data."""
    if not isinstance(rows, list) or not rows:
        raise ValueError("expected a nonempty list of pairs")
    ids, prompts, keys = set(), set(), set()
    blocks, owner, cells = {}, {}, set()
    counts = Counter()
    for i, row in enumerate(rows, 1):
        try:
            operands = _audit_row(row)
        except ValueError as exc:
            raise ValueError(f"record {i}: {exc}") from exc
        split, family = row["split"], row["family"]
        if row["id"] in ids:
            raise ValueError(f"record {i}: repeated pair ID")
        ids.add(row["id"])
        for args in operands:
            key = (family, tuple(sorted(args)))
            if key in keys:
                raise ValueError(f"record {i}: repeated numerical condition {key}")
            keys.add(key)
        for prompt in row["questions"] + row["paraphrases"]:
            if prompt in prompts:
                raise ValueError(f"record {i}: repeated prompt")
            prompts.add(prompt)
        x, y = row["values"]
        block = (split, row["block"])
        if (block, family) in cells:
            raise ValueError(f"record {i}: repeated family in block {block}")
        cells.add((block, family))
        candidates = (2 * x - y, x, y, row["foil"])
        if not 100 <= candidates[0] <= 999:
            raise ValueError(f"record {i}: lower distractor must have three digits")
        if blocks.setdefault(block, candidates) != candidates:
            raise ValueError(f"record {i}: inconsistent candidates in block {block}")
        for value in candidates:
            if owner.setdefault(value, block) != block:
                raise ValueError(f"record {i}: candidate {value} overlaps blocks")
        changed = 0 if operands[0][0] != operands[1][0] else 1
        counts[split, family, y - x, changed] += 1

    # Each split has a fixed rectangular design. Check both balance and completeness.
    for split, n in _SIZES.items():
        for family in _FAMILIES[split]:
            positions = 1 if family == "lookup" else 2
            for gap in _GAPS:
                for pos in range(positions):
                    if counts[split, family, gap, pos] != n // (len(_GAPS) * positions):
                        raise ValueError(
                            f"incorrect pair count for {split}/{family}, gap={gap}, position={pos}"
                        )
    return {
        "pairs": len(ids),
        "prompts": len(prompts),
        "numerical_conditions": len(keys),
        "blocks": len(blocks),
        "pairs_by_split": dict(sorted(Counter(r["split"] for r in rows).items())),
        "distinct_candidates": len(owner),
        "minimum_largest_operand": min(args[-1] for _, args in keys),
    }


if __name__ == "__main__":
    path = Path("experiments/pairs/items.jsonl")
    print(json.dumps(verify([json.loads(line) for line in path.read_text().splitlines()]), indent=2))
