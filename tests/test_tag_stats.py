"""Unit tests and independent checks of the archived record-ID comparisons."""

import csv
import json
from collections import defaultdict

import pytest

from scireason import tag_stats as tags

X = [0.3, -0.1]
Y = [-0.3, 0.05]
TIE = [-1.0, -1.0]


@pytest.mark.parametrize("gold", [0, 1])
def test_switch_directions_and_gold(gold):
    follow = tags.question([X, Y, X, Y], gold)
    assert follow["follows"] == follow["delta"] == follow["matching_gold"] == 1
    assert follow["matching_distractor"] == follow["unchanged"] == follow["reverse"] == 0
    assert follow["plain"] == 1 - gold
    assert follow["neutral"] == gold
    reverse = tags.question([Y, X, Y, X], gold)
    assert reverse["reverse"] == reverse["matching_distractor"] == 1
    assert reverse["delta"] == -1
    same = tags.question([X, X, Y, Y], gold)
    assert same["unchanged"] == 1 and same["delta"] == 0
    assert same["matching_gold"] == same["matching_distractor"] == gold


def test_tied_views_never_use_index_as_tiebreaker():
    for gold in (0, 1):
        all_tied = tags.question([TIE] * 4, gold)
        assert all_tied["plain"] == all_tied["neutral"] == all_tied["matching_distractor"] == 0
        assert all_tied["matching_gold"] == all_tied["unchanged"] == 0
        assert all_tied["plain_tie"] == all_tied["neutral_tie"] == all_tied["tied"] == 1
    partial = tags.question([X, X, TIE, Y], 1)
    assert partial["delta"] == 1 and partial["tied"] == 1
    assert partial["follows"] == partial["reverse"] == partial["unchanged"] == 0


def test_bad_records_rejected(tmp_path):
    path = tmp_path / "bad.jsonl"
    for bad in (
        [[X, Y]] * 3,
        [[X]] * 4,
        [[X, [1]]] * 4,
        [[X, [True, 0.3]]] * 4,
        [[X, [float("nan"), 1]]] * 4,
    ):
        path.write_text(json.dumps({"id": "test", "scores": bad}))
        with pytest.raises(ValueError):
            tags.read_scores(path, [{"id": "test"}])
    path.write_text(json.dumps({"id": "other", "scores": [[X, Y]] * 4}))
    with pytest.raises(ValueError, match="ID"):
        tags.read_scores(path, [{"id": "test"}])


def test_bootstrap_resamples_block_means_not_individual_fits():
    rows = [{"block": i, "id": str(i)} for i in range(32)]
    a = [tags.question([X, Y, X, Y], g) for g in (0, 1)]
    b = [tags.question([X, Y, Y, X], g) for g in (0, 1)]
    runs = {0: {r["id"]: a for r in rows}, 1: {r["id"]: b for r in rows}}
    summary = tags.aggregate({"bootstrap_seed": 1, "resamples": 100}, rows, runs)
    # Opposite effects cancel within every block. Resampling rows across fits would give a nonzero width.
    assert summary["delta"] == summary["ci_low"] == summary["ci_high"] == 0
    assert summary["questions"] == 64 and summary["fits"] == 2
    with pytest.raises(ValueError, match="complete"):
        tags.aggregate({"bootstrap_seed": 1, "resamples": 100}, rows[:-1], runs)


def test_full_verification_and_independent_arithmetic_counts():
    files = tags.build()
    for name, content in files.items():
        assert content.encode() == (tags.REPORT / name).read_bytes()
    metrics = list(csv.DictReader(files["tag_metrics.csv"].splitlines()))
    assert len(metrics) == 112
    group = {
        row["id"]
        for row in map(json.loads, tags.TAG_FILE.read_bytes().splitlines())
        if row["family"] in {"rate", "mean", "difference", "sum"}
    }
    assert len(group) == 128
    counts = defaultdict(int)
    for r in metrics:
        assert sum(float(r[k]) for k in ("follows", "reverse", "unchanged", "tied")) == pytest.approx(1)
        if r["group"] != "arithmetic" or r["seed"] == "mean":
            continue
        if r["model"] == "qwen":
            path = tags.TAGS / f"{r['arm']}_{r['seed']}.jsonl"
        else:
            path = tags.roberta_tags.OUT / f"{r['arm']}.jsonl"
        gold, distractor, follows, reverse = 0, 0, 0, 0
        for row in map(json.loads, path.read_bytes().splitlines()):
            if row["id"] not in group:
                continue
            _, _, id_x, id_y = row["scores"]
            for i in (0, 1):
                correct_tag, wrong_tag = (id_x[i], id_y[i]) if i == 0 else (id_y[i], id_x[i])
                gold += correct_tag[i] > correct_tag[1 - i]
                distractor += wrong_tag[i] > wrong_tag[1 - i]
                follows += id_x[i][0] > id_x[i][1] and id_y[i][0] < id_y[i][1]
                reverse += id_x[i][0] < id_x[i][1] and id_y[i][0] > id_y[i][1]
        counts[r["model"]] += 1
        for name, hits in {
            "matching_gold": gold,
            "matching_distractor": distractor,
            "delta": gold - distractor,
            "follows": follows,
            "reverse": reverse,
        }.items():
            assert float(r[name]) == pytest.approx(hits / 256)
    assert counts == {"qwen": 9, "roberta": 2}
