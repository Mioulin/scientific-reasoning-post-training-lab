"""Fit-probe checks use only archived data and the Python standard library."""

import csv
import json
from pathlib import Path

import pytest

from scireason import fit_probe as probe


def test_archive_without_weights(monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    cfg, items = probe.settings()
    text = probe.derive(cfg, items, probe.menus(cfg, items))
    assert probe.REPORT.read_bytes() == text.encode()
    rows = list(csv.DictReader(text.splitlines()))
    assert len(rows) == 3 * (3 * 2 * 3 + 8)
    train = [r for r in rows if r["split"] == "train"]
    for arm in cfg["arms"]:
        for seed in cfg["seeds"]:
            for stage in ("initial", "final"):
                by_group = {
                    r["group"]: r
                    for r in train
                    if r["menu"] == arm and int(r["seed"]) == seed and r["stage"] == stage
                }
                assert int(by_group["arithmetic"]["comparisons"]) == 288
                assert int(by_group["lookup"]["comparisons"]) == 96
                for key in ("comparisons", "correct", "joint_correct", "tied_comparisons"):
                    assert int(by_group["all"][key]) == sum(
                        int(by_group[g][key]) for g in ("arithmetic", "lookup")
                    )
    assert all(r["menu"] == "compact" and r["stage"] == "initial" for r in rows if r["split"] == "test")


def test_train_and_test_inputs_are_separate_and_inits_are_shared():
    cfg, items = probe.settings()
    groups = probe.menus(cfg, items)
    train = set(probe.sequences([groups[a] for a in cfg["arms"]]))
    test = set(probe.sequences([groups["compact"]]))
    assert len(train) == 1056 and len(test) == 1536 and train.isdisjoint(test)
    jobs = list(probe.jobs(cfg, groups))
    assert len(jobs) == 12
    for seed in cfg["seeds"]:
        panel = {arm: set(strings) for _, s, arm, strings in jobs if s == seed}
        assert panel[None] == train | test
        for a in cfg["arms"]:
            assert len(panel[a]) == 768 and panel[a] <= train


def test_always_lower_rule_depends_on_the_menu():
    cfg, items = probe.settings()
    groups = probe.menus(cfg, items)
    low = {(q, a): -json.loads(a)["answer"] for q, a in probe.sequences(groups.values())}
    results = {k: probe.summarize(pairs, low) for k, pairs in groups.items()}
    assert results["one_sided"]["correct"] == 384
    assert results["block_balanced"]["correct"] == 192
    assert results["block_balanced"]["joint_correct"] == 96
    assert results["mirrored"]["correct"] == 192
    assert results["mirrored"]["joint_correct"] == 0
    assert results["compact"]["correct"] == 384
    assert results["compact"]["joint_correct"] == 0


def test_ties_fail_strict_decisions():
    pairs = [({}, [("a", 1, 2), ("b", 2, 1)])]
    scores = {("a", 1): 1, ("a", 2): 1, ("b", 2): 2, ("b", 1): 1}
    r = probe.summarize(pairs, scores)
    assert r["point"] == 0.5 and r["joint"] == 0 and r["tied_comparisons"] == 1
    with pytest.raises(ValueError, match="finite"):
        probe.summarize(pairs, {**scores, ("b", 1): float("nan")})


def test_answer_identity_checked_even_with_updated_digest(tmp_path):
    f = tmp_path / "fake.jsonl"
    f.write_text(json.dumps({"id": "item", "question": 0, "answer": 917, "score": 1.5}) + "\n")
    info = {"scores_sha256": probe.sha(f), "sequences": 1, "abs_errors": [0] * 6}
    items = [{"id": "item", "questions": ["prompt", "other"]}]
    with pytest.raises(ValueError, match="identity"):
        probe.read_scores(f, info, items, [("prompt", '{"answer":918,"abstain":false}')])
