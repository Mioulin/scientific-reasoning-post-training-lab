"""Direct tests of the switch estimand, fixed-ID joint score and paired uncertainty."""

import csv
import itertools
import json

import pytest

from scireason import transfer_stats as ts


def test_following_an_id_never_gets_a_complete_pair_right():
    m = ts.item_metrics([(0, 0), (1, 1)])
    assert m["matching_gold"] == m["switch"] == m["follows"] == 1
    assert m["joint"] == m["matching_distractor"] == m["reverse"] == 0
    assert m["point"] == 0.5
    assert ts.item_metrics([(0, 1)])["joint"] == 1
    assert ts.item_metrics([(0, 1)])["switch"] is None


def test_absolute_switches_capture_opposite_directions():
    # Q0 follows while Q1 reverses. The signed effect cancels completely.
    m = ts.item_metrics([(0, 1), (1, 0)])
    assert m["switch"] == 1 and m["id_effect"] == 0
    assert m["follows"] == m["reverse"] == 0.5
    assert m["joint_x"] == 1 and m["joint_y"] == 0 and m["joint"] == 0.5
    assert m["matching_gold"] == m["matching_distractor"] == 0.5


def test_switch_ties_and_accuracy_for_all_small_cases():
    for values in itertools.product((0, 1, None), repeat=4):
        decision = [values[:2], values[2:]]
        m = ts.item_metrics(decision)
        switches = tied = correct = 0
        for q in (0, 1):
            choices = {decision[0][q], decision[1][q]}
            switches += choices == {0, 1}
            tied += None in choices
            correct += sum(view[q] == q for view in decision)
        assert (m["switch"], m["tied"]) == (switches / 2, tied / 2)
        assert m["point"] == correct / 4
        assert m["joint"] == decision.count((0, 1)) / 2
        assert m["joint_ties"] == sum(None in view for view in decision) / 2
        assert m["point_ties"] == values.count(None) / 4


def test_bad_scores_fail_before_aggregation(tmp_path):
    rows = [{"id": "a", "questions": ["qa", "qb"], "values": [270, 277]}]
    path = tmp_path / "scores.jsonl"
    for bad in ([[[1, 2], [3, 4]]] * 4, [[[1, 2]]] * 5, [[[1, 2], [3, float("inf")]]] * 5):
        path.write_text(json.dumps({"id": "a", "scores": bad}))
        with pytest.raises(ValueError):
            ts.read_scores(path, rows)


def test_bootstrap_preserves_block_and_seed_pairing():
    cfg = {"seeds": [1, 2], "resamples": 1000, "bootstrap_seed": 17}
    left = [0.0, 0.5] * 16
    right = [0.5, 1.0] * 16
    c = ts.contrast(cfg, {1: left, 2: right}, {1: right, 2: left})
    assert c["by_seed"] == {"1": -0.5, "2": 0.5}
    assert c["delta"] == 0 and c["interval"] == [0.0, 0.0]
    shift = ts.contrast(cfg, {1: left, 2: left}, {1: right, 2: right})
    assert shift["delta"] == -0.5 and shift["interval"] == [-0.5, -0.5]


def test_archive_and_independent_primary_recount():
    files = ts.build()
    for name, content in files.items():
        assert content.encode() == (ts.REPORT / name).read_bytes()
    metrics = list(csv.DictReader(files["transfer_metrics.csv"].splitlines()))
    assert len(metrics) == 3 * 4 * 7 * 3
    summary = json.loads(files["transfer_summary.json"])
    arithmetic = {
        r["id"]
        for r in map(json.loads, ts.FILE.read_bytes().splitlines())
        if r["family"] in ("rate", "difference", "mean", "sum")
    }
    assert len(arithmetic) == 128
    for seed, delta in summary["primary"]["by_seed"].items():
        rates = {}
        for arm in ("shuffled", "collision", "mirrored"):
            count = hits = pairs = 0
            path = ts.SCORES / f"{arm}_{seed}.jsonl"
            for entry in map(json.loads, path.read_bytes().splitlines()):
                if entry["id"] not in arithmetic:
                    continue
                left, right = entry["scores"][-2:]
                for (a, b), (c, d) in zip(left, right, strict=True):
                    count += (a - b) * (c - d) < 0
                for (a, b), (c, d) in (left, right):
                    hits += int(a > b) + int(d > c)
                    pairs += a > b and d > c
            rates[arm] = count / 256
            (match,) = [
                r
                for r in metrics
                if r["arm"] == arm
                and r["seed"] == seed
                and r["context"] == "suffix"
                and r["group"] == "arithmetic"
            ]
            assert float(match["switch"]) == pytest.approx(count / 256)
            assert float(match["point"]) == pytest.approx(hits / 512)
            assert float(match["joint"]) == pytest.approx(pairs / 256)
        assert delta == rates["collision"] - rates["shuffled"]
