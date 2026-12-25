"""Adversarial checks on the actual release, with no generator or model imports."""

import json
import re
from copy import deepcopy
from pathlib import Path

import pytest

from scireason.pairs_verify import verify

SOURCE = Path(__file__).resolve().parents[1] / "experiments/pairs/items.jsonl"
ROWS = [json.loads(line) for line in SOURCE.read_text().splitlines()]


def example(family):
    return deepcopy(next(r for r in ROWS if r["family"] == family))


def replace_operands(row, index, *args):
    for key in ("questions", "paraphrases"):
        digits = iter(map(str, args))
        row[key][index] = re.sub(r"[0-9]+", lambda _, nums=digits: next(nums), row[key][index])


def test_release_design_and_order_independence():
    result = verify(ROWS)
    assert result["pairs_by_split"] == {"train": 192, "dev": 32, "test": 384}
    assert (result["pairs"], result["blocks"], result["distinct_candidates"]) == (608, 120, 480)
    assert (result["prompts"], result["numerical_conditions"]) == (2432, 1216)
    assert result["minimum_largest_operand"] >= 200
    assert verify(ROWS[::-1]) == result


@pytest.mark.parametrize("family", ["rate", "difference", "mean", "lookup", "sum", "maximum"])
def test_plausible_but_wrong_labels(family):
    row = example(family)
    row["values"] = [v + 1 for v in row["values"]]
    row["foil"] += 1
    with pytest.raises(ValueError, match="oracle mismatch"):
        verify([row])


@pytest.mark.parametrize("family,operands", [("rate", (1201, 2)), ("mean", (500, 501))])
def test_fractional_answers_are_not_rounded(family, operands):
    row = example(family)
    replace_operands(row, 0, *operands)
    with pytest.raises(ValueError, match="exact integer"):
        verify([row])


def test_question_and_paraphrase_are_independently_checked():
    row = example("mean")
    row["questions"][0] = row["questions"][0].replace("mean", "sum")
    with pytest.raises(ValueError, match="wording"):
        verify([row])
    row = example("mean")
    row["paraphrases"].reverse()
    with pytest.raises(ValueError, match="paraphrase changes"):
        verify([row])


def test_both_changed_or_different_digit_width_despite_correct_answers():
    row = example("difference")
    x, y = row["values"]
    replace_operands(row, 0, x + 2000, 2000)
    replace_operands(row, 1, y + 3000, 3000)
    with pytest.raises(ValueError, match="exactly one"):
        verify([row])
    replace_operands(row, 0, 999, 999 - x)
    replace_operands(row, 1, 999 - x + y, 999 - x)
    with pytest.raises(ValueError, match="width"):
        verify([row])


def test_old_operand_range_excluded_even_for_a_correct_sum():
    row = example("sum")
    row.update(values=[250, 253], foil=256)
    replace_operands(row, 0, 121, 129)
    replace_operands(row, 1, 124, 129)
    with pytest.raises(ValueError, match="historical range"):
        verify([row])


def test_foil_and_cross_split_ownership():
    row = example("lookup")
    row["foil"] += 1
    with pytest.raises(ValueError, match="foil"):
        verify([row])
    # The upper foil of the first block is the derived lower foil in the next.
    a, b = example("lookup"), example("lookup")
    for r, start in ((a, 400), (b, 409)):
        r.update(values=[start, start + 3], foil=start + 6)
        replace_operands(r, 0, start)
        replace_operands(r, 1, start + 3)
    b.update(split="dev", id="dev-000-lookup")
    with pytest.raises(ValueError, match="overlaps blocks"):
        verify([a, b])


def test_repeated_operands_and_inconsistent_blocks():
    a = example("rate")
    duplicate = dict(a, id="train-001-rate", block=1)
    with pytest.raises(ValueError, match="numerical condition"):
        verify([a, duplicate])
    b = example("lookup")
    b.update(values=[410, 417], foil=424)
    replace_operands(b, 0, 410)
    replace_operands(b, 1, 417)
    with pytest.raises(ValueError, match="inconsistent candidates"):
        verify([a, b])


def test_incomplete_design_and_held_out_families():
    with pytest.raises(ValueError, match="incorrect pair count"):
        verify(ROWS[:-1])
    with pytest.raises(ValueError, match="split/family"):
        verify([dict(example("maximum"), split="dev")])
    with pytest.raises(ValueError, match="block number"):
        verify([dict(example("mean"), block=False)])
