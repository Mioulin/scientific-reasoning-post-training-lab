"""Check the interventions and independently recover the zero-shot baseline."""

import json
from collections import Counter, defaultdict
from fractions import Fraction

from scireason import likelihood
from scireason.pair_design import preferences, settings
from scireason.pairs import FAMILIES, encode
from scireason.tag_items import TAG_FILE, generate_tags, prompts, values
from scireason.transfer_study import assignment, menus


def test_tag_truth_and_isolation():
    _, main = settings()
    rows = list(generate_tags())
    assert encode(rows) == TAG_FILE.read_bytes()
    used = set()
    keys = set()
    for row in main:
        x, y = row["values"]
        used.update((x, y, row["foil"], 2 * x - y))
        keys.update((row["family"], tuple(sorted(values(q)))) for q in row["questions"])
    assert len(used) == 480
    for row in rows:
        x, y = row["values"]
        z = row["foil"]
        if row["family"] == "rate":
            assert not {x, y, z} & used
            used.update((x, y, z))
        plain, neutral, left, right = list(prompts(row))
        for j, q in enumerate(plain):
            f = row["family"]
            nums = values(q)
            key = f, tuple(sorted(nums))
            assert key not in keys
            keys.add(key)
            assert neutral[j] == f"Record ID {z}. " + q
            assert left[j] == f"Record ID {x}. " + q
            assert right[j] == f"Record ID {y}. " + q
            val = {
                "rate": lambda nums=nums: Fraction(*nums),
                "mean": lambda nums=nums: Fraction(sum(nums), 2),
                "difference": lambda nums=nums: nums[0] - nums[1],
                "lookup": lambda nums=nums: nums[0],
                "sum": lambda nums=nums: sum(nums),
                "maximum": lambda nums=nums: max(nums),
            }[f]()
            assert val == row["values"][j]
            assert set(nums) & {x, y, z} == ({val} if f in ("maximum", "lookup") else set())
    assert len(used) == 576 and len(keys) == 1600


def test_same_training_id_histogram_and_balanced_collisions():
    _, items = settings()
    shuffled, collision = assignment(items).values()
    assert len(set(shuffled.values())) == 48
    assert Counter(shuffled.values()) == Counter(collision.values())
    strata = defaultdict(Counter)
    data = menus(items)
    source = list(preferences(items, "mirrored"))
    train = [r for r in items if r["split"] == "train"]
    for i, r in enumerate(train):
        x, y = r["values"]
        k = r["block"]
        assert shuffled[k] not in (x, y) and collision[k] in (x, y)
        if r["family"] == "rate":
            p, t = map(values, r["questions"])
            strata[y - x, p[0] == t[0]][collision[k] == x] += 1
        for j, q in enumerate(r["questions"]):
            assert shuffled[k] not in values(q)
            _, a, b = source[2 * i + j]
            for arm, idx in [("shuffled", shuffled), ("collision", collision)]:
                assert data[arm][2 * i + j] == (f"Record ID {idx[k]}. " + q, a, b)
    assert len(strata) == 8 and all(sorted(v.values()) == [3, 3] for v in strata.values())


def test_likelihood_baseline_raw():
    d = likelihood.analyze()
    assert json.loads(likelihood.SUMMARY.read_text()) == d
    n = point = joint = 0
    for line in (likelihood.OUT / "scores.jsonl").read_bytes().splitlines():
        entry = json.loads(line)
        if entry["id"].startswith("test-") and entry["id"].split("-")[-1] in FAMILIES[:3]:
            (p, q), (a, b) = entry["scores"][0]
            n += 1
            point += (p > q) + (a < b)
            joint += p > q and a < b
    assert n == 192
    assert d["test_arithmetic"]["joint"] == joint / n
    assert d["test_arithmetic"]["point"] == point / (2 * n)
