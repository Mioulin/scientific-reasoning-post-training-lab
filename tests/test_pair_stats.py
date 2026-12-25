"""Offline statistical checks, including a direct count from the archived score matrices."""

import csv
import io
import json
import math
from pathlib import Path

import numpy as np
import pytest

from scireason import pair_stats as stats
from scireason.pair_design import settings


@pytest.mark.parametrize(
    "margins,one_sided,point,outcome,context",
    [
        ((2, -1), False, 1, "joint", 1),
        ((-1, 2), False, 0, "both_wrong", 0),
        ((2, 1), False, 0.5, "mixed", 1),
        ((-2, -1), False, 0.5, "mixed", 0),
        ((0, -1), False, 0.5, "ties", 1),
        ((0, 0), False, 0, "ties", 0),
        ((2, 1), True, 1, "joint", None),
        ((2, -1), True, 0.5, "mixed", None),
    ],
)
def test_strict_outcomes_and_margin_direction(margins, one_sided, point, outcome, context):
    for values in (margins, np.asarray(margins, dtype=float)):
        r = stats.metrics(values, one_sided)
        assert r["point"] == point and r["context"] == context
        assert r[outcome] == 1 and sum(r[k] for k in ("joint", "both_wrong", "mixed", "ties")) == 1
        assert r["always_lower"] == int(min(margins) > 0)


def test_style_change_counts_decisions_not_pairs():
    rows = [{"id": "a"}, {"id": "b"}]
    scores = {
        ("a", "compact"): (1, -2),
        ("a", "indent"): (2, 3),
        ("b", "compact"): (-4, 2),
        ("b", "indent"): (-2, 1),
    }
    result = stats.grouped(rows, scores, "indent")
    assert result["changed_from_compact"] == 0.25
    assert result["both_wrong"] == result["mixed"] == 0.5


def test_exact_tilt_matches_enumerating_two_actions():
    # At inverse temperature 1, odds of the correct action are 3, 1/2 and 1.
    margins = [2 * math.log(3), -2 * math.log(2), 0]
    assert stats.tilt(margins, 2, 0) == (0.5, 0)
    acc, gain = stats.tilt(margins, 2, 1)
    assert acc == pytest.approx((0.75 + 1 / 3 + 0.5) / 3)
    assert gain == pytest.approx((math.log(3) / 4 + math.log(2) / 6) / 3)
    assert stats.tilt(margins, 2, "greedy") == pytest.approx((0.5, math.log(6) / 6))
    with pytest.raises(ValueError):
        stats.tilt(margins, 0, 1)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_nonfinite_values_are_rejected(bad):
    with pytest.raises(ValueError):
        stats.metrics((1, bad))
    with pytest.raises(ValueError):
        stats.tilt([1, bad], 1, 1)
    with pytest.raises(ValueError):
        stats.tilt([1, -1], bad, 1)


def test_nonfinite_reference_error_cannot_pass_verification(monkeypatch):
    cfg, items = settings()
    report = Path("experiments/pairs/evaluation.json")
    altered = json.loads(report.read_text())
    altered["fits"]["one_sided_17"]["abs_errors"][-1] = math.nan
    original = Path.read_text

    def read(path, *args, **kwargs):
        return json.dumps(altered) if path == report else original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    with pytest.raises(ValueError):
        stats.load_raw(cfg, items)


def test_primary_against_independent_recount_of_raw_scores():
    cfg, items = settings()
    files = stats.analyze(cfg, items, stats.load_raw(cfg, items))
    report = json.loads(files["summary.json"])
    primary = report["primary"]
    # Count raw matrix inequalities directly, without menu(), metrics() or interval().
    # Axes are arm, matched seed, independent sampling block and task family.
    arms = ("one_sided", "mirrored", "block_balanced")
    seeds = (17, 29, 41)
    families = ("rate", "difference", "mean")
    success = np.full((3, 3, 64, 3), -1, dtype=int)
    for i, arm in enumerate(arms):
        for j, seed in enumerate(seeds):
            path = Path("experiments/pairs/scores") / f"{arm}_{seed}.jsonl"
            for line in path.read_text().splitlines():
                row = json.loads(line)
                split, block, family = row["id"].split("-")
                if split == "test" and family in families and row["condition"] == "compact":
                    (ax, ay), (bx, by) = row["scores"]
                    index = (i, j, int(block), families.index(family))
                    assert success[index] == -1
                    success[index] = int(ax > ay and by > bx)
    assert success.min() >= 0
    assert report["n_blocks"] == 64 and report["n_arithmetic_pairs"] == 192
    for i, arm in enumerate(arms):
        assert report[arm]["arithmetic"]["compact"]["joint"] == pytest.approx(success[i].mean())
    diff = success[1] - success[0]
    per_seed = diff.mean(axis=(1, 2))
    per_block = diff.mean(axis=(0, 2))
    saved = list(csv.DictReader(io.StringIO(files["blocks.csv"])))
    assert [int(r["block"]) for r in saved] == list(range(64))
    assert [float(r["delta"]) for r in saved] == pytest.approx(per_block, abs=1e-9)
    assert primary["delta"] == pytest.approx(diff.mean())
    assert [primary["by_seed"][str(s)] for s in seeds] == pytest.approx(per_seed)
    bootstrap = np.random.default_rng(9173).choice(per_block, size=(10000, 64)).mean(axis=1)
    bounds = np.percentile(bootstrap, [2.5, 97.5])
    assert primary["interval"] == pytest.approx(bounds)
    assert primary["criterion_met"] is bool(bounds[0] > 0 and per_seed.min() > 0)


def test_positive_block_interval_alone_is_insufficient():
    cfg, items = settings()
    panel = {}
    # Two seeds improve on every block, the third regresses on every block.
    for arm in cfg["arms"]:
        for seed in cfg["seeds"]:
            wins = (arm == "mirrored") == (seed != 41)
            panel[arm, seed] = {
                (r["id"], cond): (1.0, -1.0 if wins else 1.0)
                for r in items
                if r["split"] != "train"
                for cond in stats.CONDITIONS
            }
    primary = json.loads(stats.analyze(cfg, items, panel)["summary.json"])["primary"]
    assert primary["interval"] == pytest.approx([1 / 3, 1 / 3])
    assert primary["by_seed"] == {"17": 1.0, "29": 1.0, "41": -1.0}
    assert not primary["criterion_met"]
