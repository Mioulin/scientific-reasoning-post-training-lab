"""Synthetic checks for the probe objective and the interpretation of pair outcomes."""

import math

import pytest
import torch

from scireason.roberta_probe import alternatives, design, fit, outcomes

ITEM = {"split": "train", "values": [2, 5], "foil": 8, "questions": ["a", "b"]}


def test_target_minus_distractor_and_split_boundary():
    features = {(q, v): torch.tensor([float(v)]) for q in ITEM["questions"] for v in (2, 5, 8)}
    assert design([ITEM], features, "one_sided").flatten().tolist() == [-3, -3]
    assert design([ITEM], features, "mirrored").flatten().tolist() == [-3, 3]
    with pytest.raises(ValueError, match="train"):
        design([{**ITEM, "split": "dev"}], features, "mirrored")


def test_ridge_one_feature_analytic_solution():
    # Mean squared normalized difference is one, mean difference is 4.
    slope, info = fit(torch.tensor([[1.0], [7.0]]), 0.01)
    assert info["scale"] == pytest.approx(5)
    assert slope.item() == pytest.approx(4 / (25 * 1.01))
    assert info["residual_l2"] < 1e-6
    with pytest.raises(ValueError, match="scale"):
        fit(torch.zeros((3, 2)), 0.01)


@pytest.mark.parametrize(
    "scores,kind,correct,unchanged",
    [
        ([[2, 1], [1, 4]], "both_correct", 2, 0),
        ([[1, 2], [4, 1]], "both_wrong", 0, 0),
        ([[2, 1], [4, 1]], "mixed", 1, 1),
        ([[2, 2], [1, 4]], "ties", 1, 0),
    ],
)
def test_shared_candidate_outcomes(scores, kind, correct, unchanged):
    result = outcomes(ITEM["values"], alternatives(ITEM, "mirrored"), scores)
    assert result[kind] == 1 and result["correct"] == correct and result["unchanged"] == unchanged


def test_control_separates_equal_rank_from_equal_value():
    pairs = alternatives(ITEM, "one_sided")
    same_rank = outcomes(ITEM["values"], pairs, [[2, 1], [3, 2]])
    assert same_rank["both_correct"] == same_rank["same_rank"] == 1
    assert same_rank["unchanged"] == 0
    same_value = outcomes(ITEM["values"], pairs, [[1, 2], [3, 2]])
    assert same_value["mixed"] == same_value["unchanged"] == 1
    assert same_value["same_rank"] == 0
    with pytest.raises(ValueError, match="score"):
        outcomes(ITEM["values"], pairs, [[math.nan, 2], [2, 3]])


def test_archived_scores_by_family():
    """Recount the archive via signed margins, independently of the production aggregator."""
    import csv
    import json
    from collections import Counter, defaultdict
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    out = root / "reports/roberta_probe"
    items = {
        r["id"]: r
        for r in map(json.loads, (root / "experiments/pairs/items.jsonl").read_bytes().splitlines())
        if r["split"] == "test"
    }
    grouped = defaultdict(Counter)
    seen = set()
    for row in map(json.loads, (out / "scores.jsonl").read_bytes().splitlines()):
        question, view = row["id"], row["view"]
        item = items[question]
        x, y = item["values"]
        control = view == "one_sided_control"
        assert row["candidates"] == [[x, y], [y, item["foil"]] if control else [x, y]]
        assert (question, view) not in seen
        seen.add((question, view))
        for head, ((a, b), (c, d)) in row["scores"].items():
            hits = int(a > b) + int(c > d if control else d > c)
            ties = int(a == b) + int(c == d)
            for family in (item["family"], "all"):
                counter = grouped[view, head, family]
                counter["correct"] += hits
                counter["point_ties"] += ties
                counter["pairs"] += 1
                if ties:
                    counter["ties"] += 1
                else:
                    counter[{2: "both_correct", 1: "mixed", 0: "both_wrong"}[hits]] += 1
                    same = (a > b) == (c > d)
                    counter["same_rank"] += same
                    counter["unchanged"] += (b > a and c > d) if control else same
    assert len(seen) == 1152
    assert len(grouped) == 42
    for row in csv.DictReader((out / "metrics.csv").read_text().splitlines()):
        expected = grouped.pop((row.pop("view"), row.pop("head"), row.pop("family")))
        assert float(row.pop("point_accuracy")) == pytest.approx(
            expected["correct"] / (2 * expected["pairs"]), abs=0.00000051
        )
        assert all(int(value) == expected[field] for field, value in row.items())
    assert not grouped


def test_displayed_candidate_diagnostic():
    """Post hoc data diagnostic. Match whole decimal numbers, independently of model scores."""
    import json
    import re
    from collections import Counter
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "experiments/pairs/items.jsonl"
    count = Counter()
    for row in map(json.loads, path.read_bytes().splitlines()):
        if row["split"] != "test":
            continue
        displayed = row["family"] in ("lookup", "maximum")
        for i, text in enumerate(row["questions"]):
            values = set(map(int, re.findall(r"[0-9]+", text)))
            assert (row["values"][i] in values) == displayed
            assert row["values"][1 - i] not in values
            count[displayed] += 1
    assert count == {True: 256, False: 512}
