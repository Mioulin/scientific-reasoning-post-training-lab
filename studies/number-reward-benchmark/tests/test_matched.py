"""Audit the matched follow-up directly from the two data files."""

import itertools
import json
import re
import unittest
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
ARMS = {"sum3", "difference3", "difference4", "select"}
GAPS = (10, 20, 100, 200)
LABELS = ("Record ID", "Archive code")
POSITIONS = ("prefix", "suffix")


def records(filename):
    return list(
        map(json.loads, (DATA / filename).read_text(encoding="utf-8").splitlines())
    )


class MatchedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = records("matched.jsonl")

    def test_panel(self):
        self.assertEqual(len(self.rows), 32)
        self.assertEqual(
            {r["id"] for r in self.rows}, {f"match-{i:02d}" for i in range(32)}
        )
        texts = []
        for r in self.rows:
            self.assertEqual(r["split"], "test")
            self.assertIs(r["crossed"], False)
            self.assertEqual(set(r["questions"]), ARMS)
            for pair in r["questions"].values():
                self.assertEqual(len(pair), 2)
                texts.extend(pair)
        self.assertEqual(len(set(texts)), 256)

    def test_assigned_conditions_and_shift(self):
        cells = Counter()
        for r in self.rows:
            with self.subTest(block=r["id"]):
                x, y = r["values"]
                nx, ny = r["near"]
                self.assertEqual(r["gap"], y - x)
                self.assertEqual(nx - x, ny - y)
                self.assertLess(abs(nx - x), abs(nx - y))
                self.assertLess(abs(ny - y), abs(ny - x))
                cells[r["label"], r["position"], r["gap"], nx - x] += 1
        expected = itertools.product(LABELS, POSITIONS, GAPS, (-1, 1))
        self.assertEqual(cells, Counter(expected))

    def test_disjoint_candidates_and_controls(self):
        old = {
            number
            for row in records("items.jsonl")
            for number in row["values"] + row["near"]
        }
        self.assertEqual(len(old), 576)
        seen = set()
        for row in self.rows:
            with self.subTest(block=row["id"]):
                nums = row["values"] + row["near"]
                self.assertTrue(all(type(n) is int and 100 <= n <= 999 for n in nums))
                self.assertEqual(len(set(nums)), 4)
                self.assertTrue(seen.isdisjoint(nums))
                self.assertTrue(old.isdisjoint(nums))
                seen.update(nums)
        self.assertEqual(len(seen), 128)

    def test_arithmetic_from_text(self):
        for row in self.rows:
            right = set()
            for i, gold in enumerate(row["values"]):
                with self.subTest(block=row["id"], question=i):
                    parsed = {}
                    for arm in ("sum3", "difference3", "difference4"):
                        text = row["questions"][arm][i]
                        match = re.fullmatch(
                            r"Calculate ([1-9]\d*) ([+-]) ([1-9]\d*)\.", text
                        )
                        self.assertIsNotNone(match, text)
                        left, op, rhs = match.groups()
                        self.assertEqual(op, "+" if arm == "sum3" else "-")
                        width = 4 if arm == "difference4" else 3
                        self.assertEqual((len(left), len(rhs)), (width, width))
                        a, b = int(left), int(rhs)
                        self.assertEqual(a + b if op == "+" else a - b, gold)
                        self.assertTrue({a, b}.isdisjoint(row["values"] + row["near"]))
                        parsed[arm] = a, b
                    a, b = parsed["difference3"]
                    self.assertEqual(parsed["difference4"], (a + 1000, b + 1000))
                    right.update([b, parsed["sum3"][1]])
            self.assertEqual(len(right), 1)

    def test_channels_from_text(self):
        orders = Counter()
        for row in self.rows:
            with self.subTest(block=row["id"]):
                readings = set()
                requests = []
                for text, gold in zip(
                    row["questions"]["select"], row["values"], strict=True
                ):
                    match = re.fullmatch(
                        r"A = (\d{3}), B = (\d{3})\. Give the value of ([AB])\.", text
                    )
                    self.assertIsNotNone(match, text)
                    a, b, channel = match.groups()
                    readings.add((int(a), int(b)))
                    requests.append(channel)
                    self.assertEqual(int(a if channel == "A" else b), gold)
                self.assertEqual(len(readings), 1)
                self.assertCountEqual(requests, "AB")
                orders[row["label"], row["position"], row["gap"], requests[0]] += 1
        self.assertEqual(
            orders, Counter(itertools.product(LABELS, POSITIONS, GAPS, "AB"))
        )
