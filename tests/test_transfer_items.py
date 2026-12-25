"""Independently audit transfer answers, split separation and irrelevant-number placement."""

import json
import re
from collections import Counter
from fractions import Fraction

import pytest

from scireason.transfer_items import FILE, generate_transfer, verify_transfer, views


def numbers(q):
    return tuple(map(int, re.findall(r"[0-9]+", q)))


def oracle(family, args):
    if family == "lookup":
        (a,) = args
        return a
    a, b = args
    return {
        "rate": Fraction(a, b),
        "difference": a - b,
        "mean": Fraction(a + b, 2),
        "sum": a + b,
        "maximum": max(a, b),
    }[family]


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_transfer_is_reproducible_and_disjoint():
    rows = read(FILE)
    assert rows == list(generate_transfer())
    assert verify_transfer(reversed(rows)) == {"blocks": 32, "pairs": 192, "new_candidates": 64}
    reserved, keys = set(), set()
    for path in ["items.jsonl", "tag_items.jsonl"]:
        for r in read(FILE.with_name(path)):
            x, y = r["values"]
            reserved.update((x, y, r["foil"]))
            if path == "items.jsonl":
                reserved.add(x - (y - x))
            for q in r["questions"]:
                keys.add((r["family"], tuple(sorted(numbers(q)))))
    assert len(reserved) == 576
    available = set(range(250, 950)) - reserved
    strata, used = Counter(), set()
    for r in rows:
        f, candidates = r["family"], set(r["values"])
        assert candidates <= available
        if f == "rate":
            x, y = sorted(candidates)
            left, right = map(numbers, r["questions"])
            strata[y - x, int(left[0] == right[0])] += 1
            assert used.isdisjoint(candidates)
            used.update(candidates)
        for q, expected in zip(r["questions"], r["values"], strict=True):
            args = numbers(q)
            key = (f, tuple(sorted(args)))
            assert key not in keys
            keys.add(key)
            assert oracle(f, args) == expected
            literal = {expected} if f in {"lookup", "maximum"} else set()
            assert set(args) & candidates == literal
    assert strata == {(d, a): 4 for d in (1, 3, 7, 13) for a in (0, 1)}
    assert len(available - used) == 60


def test_five_views_change_only_the_added_identifier():
    for r in read(FILE):
        x, y = r["values"]
        plain, pre_x, pre_y, post_x, post_y = views(r)
        assert plain == r["questions"]
        for prefix, suffix, n in ((pre_x, post_x, x), (pre_y, post_y, y)):
            assert prefix == [f"Record ID {n}. {q}" for q in plain]
            assert suffix == [f"{q} Sample code {n}." for q in plain]


def test_rejects_missing_or_duplicate_cells():
    rows = read(FILE)
    with pytest.raises(ValueError, match="Incomplete"):
        verify_transfer(rows[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        verify_transfer(rows[:-1] + [rows[0]])


def test_rejects_historical_candidates():
    rows = read(FILE)
    rows[0]["values"] = read(FILE.with_name("tag_items.jsonl"))[0]["values"]
    with pytest.raises(ValueError, match="Reused"):
        verify_transfer(rows)


def test_rejects_literal_leak_even_when_means_are_exact():
    rows = read(FILE)
    row = next(r for r in rows if r["family"] == "mean" and r["block"] == 0)
    x, y = row["values"]
    row["questions"] = [f"Measurements were {a} and {x}. Give their arithmetic mean." for a in (x, 2 * y - x)]
    with pytest.raises(ValueError, match="literal"):
        verify_transfer(rows)
