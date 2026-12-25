"""The transfer report is auditable offline, without loading the v2 checkpoint."""

from pathlib import Path

import pytest

from scireason.legacy_transfer import ARITHMETIC, FAMILIES, check, check_anchors, summarize


def test_recompute_archive_without_weights(monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    archive = check()
    assert archive["test_scores"] == 1536
    assert archive["anchors"] == 10 and archive["max_reference_drift"] < 0.01
    results = archive["results"]
    outcomes = ("joint", "both_wrong", "unchanged", "ties")
    for family in FAMILIES:
        group = results[family]
        assert sum(group[k] for k in outcomes) == group["pairs"] == 64
    for key in (*outcomes, "point_correct", "toward"):
        assert results["arithmetic"][key] == sum(results[f][key] for f in ARITHMETIC)


def test_rank_reversals_and_ties():
    scores = [
        [[2, 1], [1, 2]],  # both correct
        [[0, 1], [2, 0]],  # both wrong
        [[2, 1], [2, 1]],  # always low
        [[0, 1], [0, 1]],  # always high
        [[1, 1], [0, 1]],  # tied on first question
        [[1, 1], [1, 1]],  # tied on both
    ]
    result = summarize([{"scores": s} for s in scores])
    assert result["point_correct"] == 5
    assert result["point"] == 5 / 12
    assert result["joint_rate"] == 1 / 6
    assert result["toward"] == 2
    assert [result[k] for k in ("joint", "both_wrong", "unchanged", "ties")] == [1, 1, 2, 2]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), False, "1"])
def test_finite_scalars_only(bad):
    with pytest.raises(ValueError, match="finite scalar"):
        summarize([{"scores": [[bad, 1], [0, 2]]}])


def test_anchor_checks_both_sign_and_score():
    reference = [{"id": "a", "reward_chosen": 0.001, "reward_rejected": 0.0}]
    base = {"id": "a", "archived": [0.001, 0.0]}
    with pytest.raises(ValueError, match="ranking"):
        check_anchors([{**base, "replayed": [0.0, 0.001]}], reference)
    with pytest.raises(ValueError, match="drift"):
        check_anchors([{**base, "replayed": [1.0, 0.0]}], reference)
