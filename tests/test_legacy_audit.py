"""Regression checks for the stand-alone archive audit."""

import csv
from pathlib import Path

import pytest

from scireason.legacy_audit import build, classify, prefers_correct, prompt_blind, rescore

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "preferred,other",
    [
        ('{"answer":null}', '{"answer":4}'),
        ('{"answer":"unsupported"}', '{"answer":"supported"}'),
        ('{"answer":-2}', '{"answer":-1.5}'),
    ],
)
def test_prompt_blind_is_order_invariant(preferred, other):
    assert prompt_blind(preferred, other) == prompt_blind(other, preferred) == preferred


def test_unexpected_ties_fail_closed():
    with pytest.raises(ValueError, match="tie"):
        prefers_correct({"id": "a", "left": 1, "right": 1}, "left", "right")


def test_missing_information_and_bad_formats():
    assert rescore('{"answer":null,"abstain":true}', None, "direct") == ("correct", None, True, False)
    # Null by itself is insufficient. Preserve the distinction between a bad value and invalid JSON.
    assert rescore('{"answer":null,"abstain":false}', None, "direct") == ("wrong", None, False, False)
    assert rescore('{"answer":null,"abstain:false"}', None, "direct")[:2] == ("invalid", "json")
    assert rescore('{"answer":null}', None, "direct")[:2] == ("invalid", "keys")
    assert rescore('{"answer":false,"abstain":false}', 0, "direct")[:2] == ("invalid", "types")


def test_only_calculator_mode_accepts_literal_strings():
    text = '{"answer":"1.0005","abstain":false}'
    assert rescore(text, 1, "direct")[:2] == ("invalid", "types")
    assert rescore(text, 1, "calculator") == ("correct", None, False, True)
    with pytest.raises(ValueError, match="numeric literals"):
        rescore('{"answer":"2+3","abstain":false}', 5, "calculator")


def test_grade_disagreement_is_detected():
    row = {
        "id": "disagreement",
        "answer": 1,
        "prediction": '{"answer":0,"abstain":false}',
        "tool_used": False,
        "grade": {"correct": True, "format_valid": True, "abstained": False},
    }
    with pytest.raises(ValueError, match="Grading mismatch"):
        classify(row, "direct")


def test_archived_artifacts_match_and_partitions_balance():
    artifacts = build(ROOT)
    for name, content in artifacts.items():
        assert (ROOT / "reports" / "legacy_audit" / name).read_bytes() == content.encode()
    for row in csv.DictReader(artifacts["reward.csv"].splitlines()):
        assert int(row["correct"]) == int(row["kept_correct"]) + int(row["gained"])
        assert int(row["pairs"]) == int(row["correct"]) + int(row["lost"]) + int(row["kept_wrong"])
    tools = list(csv.DictReader(artifacts["toolstudy.csv"].splitlines()))
    for row in tools:
        assert int(row["predictions"]) == sum(int(row[k]) for k in ("correct", "valid_wrong", "invalid"))
        assert int(row["abstention_required"]) == sum(
            int(row[k]) for k in ("correct_abstention", "missed_invalid", "missed_valid")
        )
    primary = [r for r in tools if r["family"] == "all" and r["policy"] not in ("sft", "dpo")]
    assert sum(int(r["predictions"]) for r in primary) == 4032
    assert sum(int(r["executed_literals"]) for r in primary) == 28
    for row in csv.DictReader(artifacts["sft_to_dpo.csv"].splitlines()):
        total = sum(int(v) for k, v in row.items() if "_to_" in k)
        assert total == (432 if row["family"] == "all" else 36)
