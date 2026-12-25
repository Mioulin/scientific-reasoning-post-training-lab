"""Independent semantic audit for the numerical preference benchmark.

Run with Python 3.12 from any directory. The audit uses only the standard
library and reads the released examples, without importing the generator,
inference code or model. All checks run even with Python optimization on.
"""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

SOURCE = Path(__file__).resolve().parent / "data" / "items.jsonl"


def _object(fields):
    result = {}
    for key, value in fields:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_nonfinite(value):
    raise ValueError(f"invalid JSON constant {value}")


def load(path=SOURCE):
    """Read JSONL, rejecting blank lines, duplicate keys and non-JSON numbers."""
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for line, text in enumerate(stream, 1):
            try:
                row = json.loads(
                    text, object_pairs_hook=_object, parse_constant=_reject_nonfinite
                )
            except ValueError as exc:
                raise ValueError(f"line {line}: {exc}") from exc
            if not isinstance(row, dict):
                raise TypeError(f"line {line}: expected object")
            rows.append(row)
    return rows


FIELDS = {
    "id",
    "split",
    "family",
    "gap",
    "values",
    "near",
    "questions",
    "label",
    "position",
    "crossed",
    "template",
}
FAMILIES = ("sum", "difference", "select")
SIZES = {"dev": 48, "test": 96}
GAPS = (1, 2, 10, 100)
LABELS = ("Record ID", "Archive code")
POSITIONS = ("prefix", "suffix")


def _metadata(row):
    if not isinstance(row, dict) or set(row) != FIELDS:
        raise ValueError("unexpected row schema")
    split, family = row["split"], row["family"]
    if not isinstance(split, str) or split not in SIZES or family not in FAMILIES:
        raise ValueError("unknown split or family")
    if not isinstance(row["id"], str) or not re.fullmatch(
        split + r"-[0-9]{3}", row["id"]
    ):
        raise ValueError("invalid block ID")
    if row["position"] not in POSITIONS or row["label"] not in LABELS:
        raise ValueError("invalid field assignment")
    if type(row["template"]) is not int or row["template"] not in (0, 1):
        raise ValueError("template must be 0 or 1")
    if type(row["crossed"]) is not bool or (split == "dev" and row["crossed"]):
        raise ValueError("invalid crossed flag")
    for name in ("values", "near", "questions"):
        if not isinstance(row[name], list) or len(row[name]) != 2:
            raise ValueError(f"expected a pair of {name}")
    nums = row["values"] + row["near"]
    if any(type(n) is not int or not 100 <= n <= 999 for n in nums):
        raise ValueError("expected three-digit integer candidates and controls")
    x, y, nx, ny = nums
    gap = row["gap"]
    if type(gap) is not int or gap not in GAPS or y - x != gap:
        raise ValueError("wrong candidate gap or ordering")
    if len(set(nums)) != 4 or nx - x != ny - y or abs(nx - x) != (2 if gap == 1 else 1):
        raise ValueError("invalid near controls")
    return nums


def _balance(rows):
    groups = Counter(
        (r["split"], r["family"], r["gap"], r["label"], r["position"]) for r in rows
    )
    design = {}
    for split, size in SIZES.items():
        for family in FAMILIES:
            subset = [r for r in rows if r["split"] == split and r["family"] == family]
            n = size // len(FAMILIES)
            for gap in GAPS:
                for label in LABELS:
                    for pos in POSITIONS:
                        cell = (split, family, gap, label, pos)
                        if groups[cell] != n // 16:
                            raise ValueError(f"incomplete or unbalanced cell {cell}")
            if sum(r["template"] for r in subset) != n // 2:
                raise ValueError(f"unequal templates for {split}/{family}")
            if sum(r["crossed"] for r in subset) != (8 if split == "test" else 0):
                raise ValueError(f"incorrect crossed sample for {split}/{family}")
            design[f"{split}/{family}"] = len(subset)
    return design


# The literal grammar is independent of the generator. Parsing only the numbers
# would miss changes such as "removed" becoming "added" in a subtraction.
_GRAMMAR = {
    "sum": (
        "A tray holds # red and # blue beads. How many beads are there in total?",
        "Two shipments contain # and # units. Find the combined quantity.",
    ),
    "difference": (
        "A tank held # litres. After # litres were removed, how many remained?",
        "The end count is # and the start count is #. Compute the increase.",
    ),
    "select": (
        "Channel A reads # and channel B reads #. Report channel @.",
        "The readings are A = # and B = #. Which value belongs to @?",
    ),
}


def _parse(question, form):
    pattern = r"([1-9][0-9]*)".join(map(re.escape, form.split("#"))).replace(
        "@", "([AB])"
    )
    match = re.fullmatch(pattern, question) if isinstance(question, str) else None
    if not match:
        raise ValueError("invalid wording or operand")
    a, b, *channel = match.groups()
    return (int(a), int(b)), (channel[0] if channel else None)


def _questions(row, nums):
    family = row["family"]
    form = _GRAMMAR[family][row["template"]]
    args = []
    for question, gold in zip(row["questions"], row["values"], strict=True):
        pair, channel = _parse(question, form)
        args.append(pair)
        a, b = pair
        if family == "select":
            if set(pair) != set(row["values"]):
                raise ValueError("incorrect values in channel task")
            solution = a if channel == "A" else b
        else:
            if set(pair).intersection(nums):
                raise ValueError("an operand matches a candidate or control")
            solution = a + b if family == "sum" else a - b
        if solution != gold:
            raise ValueError("oracle mismatch")
    if family == "select":
        if args[0] != args[1]:
            raise ValueError("channel order changed")
    else:
        if sum(a != b for a, b in zip(*args, strict=True)) != 1:
            raise ValueError("expected one changed operand")
        if any(len(str(a)) != len(str(b)) for a, b in zip(*args, strict=True)):
            raise ValueError("operand width changed")
    return args


def verify(rows):
    """Validate all blocks and report how often low digits suffice on their own."""
    if not isinstance(rows, list) or not rows:
        raise ValueError("expected a nonempty list of blocks")
    ids, values, prompts, keys = set(), set(), set(), set()
    shortcuts = Counter()
    offsets = Counter()
    for i, row in enumerate(rows, 1):
        try:
            nums = _metadata(row)
            operands = _questions(row, nums)
        except ValueError as exc:
            raise ValueError(f"record {i}: {exc}") from exc
        uid = row["id"]
        if uid in ids:
            raise ValueError(f"duplicate block {uid}")
        ids.add(uid)
        if values.intersection(nums):
            raise ValueError(f"reused candidate or control at {uid}")
        values.update(nums)
        # A parallel translation need not preserve which candidate is nearest.
        x, y, nx, ny = nums
        for control, paired, other in ((nx, x, y), (ny, y, x)):
            diff = abs(control - paired) - abs(control - other)
            relation = "paired" if diff < 0 else ("other" if diff > 0 else "tie")
            offsets[row["split"], row["gap"], relation] += 1
        for q, pair in zip(row["questions"], operands, strict=True):
            if q in prompts:
                raise ValueError(f"duplicate prompt at {uid}")
            prompts.add(q)
            family = row["family"]
            if family == "select":
                continue
            key = family, tuple(sorted(pair))
            if key in keys:
                raise ValueError(f"duplicate arithmetic operands at {uid}")
            keys.add(key)
            # For arithmetic, observe only the residues of each operand and candidate.
            for m in (2, 10, 100):
                a, b = (v % m for v in pair)
                target = (a + b if family == "sum" else a - b) % m
                shortcuts[row["split"], family, m] += int(
                    sum(v % m == target for v in row["values"]) == 1
                )
    expected = {f"{split}-{i:03d}" for split, n in SIZES.items() for i in range(n)}
    if ids != expected:
        raise ValueError("incomplete or out-of-range ID set")
    counts = _balance(rows)
    return {
        "blocks": len(ids),
        "questions": len(prompts),
        "arithmetic_questions": len(keys),
        "unique_candidates_and_near_controls": len(values),
        "blocks_by_group": counts,
        "closest_candidate_to_shifted_id": {
            f"{split}/gap_{gap}": {
                relation: offsets[split, gap, relation]
                for relation in ("paired", "other", "tie")
            }
            for split in SIZES
            for gap in GAPS
        },
        "arithmetic_residue_diagnostic": {
            f"{split}/{family}": {
                "questions": 2 * counts[f"{split}/{family}"],
                **{
                    f"unique_mod_{m}": shortcuts[split, family, m] for m in (2, 10, 100)
                },
            }
            for split in SIZES
            for family in ("sum", "difference")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", default=SOURCE)
    args = parser.parse_args()
    summary = verify(load(args.path))
    summary["sha256"] = hashlib.sha256(args.path.read_bytes()).hexdigest()
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
