"""Offline consistency, direction and intervention tests."""

import unittest
from collections import Counter

import numpy as np

from analyse import (
    DATA,
    MODELS,
    PANEL,
    arrange,
    best,
    data,
    flip,
    outcomes,
    signs,
    weights,
)
from blind import order
from design import get
from prepare import ROLES, digits, fields, neutral, solutions
from verify_keys import verify


class Design(unittest.TestCase):
    def test_panel(self):
        self.assertEqual(verify(), 72)
        self.assertEqual(len({r["id"] for r in PANEL}), 72)
        self.assertEqual(len({r["hashes"][-1] for r in PANEL}), 72)
        excluded = set(get(DATA / "exclude_e5.json"))
        self.assertTrue(
            all(int(r["id"].split("-")[-1]) not in excluded for r in PANEL[:48])
        )
        for j, r in enumerate(PANEL):
            self.assertEqual(sorted(r["orders"].values()), sorted(ROLES))
            if j >= 48:
                self.assertEqual(r["paired"], PANEL[j ^ 1]["id"])
                self.assertEqual(r["role"] == "key", str(r["key"]) == r["marker"])
        for a in "abcd":
            for rows, k in [(PANEL[:48], 12), (PANEL[48:], 6)]:
                self.assertEqual(
                    Counter(r["orders"][a] for r in rows), {role: k for role in ROLES}
                )

    def test_writing(self):
        spec = get(DATA / "inputs.json")
        self.assertEqual(solutions(PANEL), spec["candidates"])
        reviews = get(DATA / "review.json")
        self.assertEqual(set(reviews["ratings"]), set(order()))
        self.assertEqual(len(set(order().values())), 288)
        for r, group in zip(PANEL, spec["candidates"], strict=True):
            self.assertEqual(len({v["author"] for v in group}), 4)
            self.assertEqual(
                [v["value"] == r["key"] for v in group], [True, False, False, False]
            )
            self.assertEqual(len({tuple(v["steps"]) for v in group}), 4)
            self.assertTrue(
                all(
                    len(c["steps"]) == 3
                    and c["text"].endswith("The answer is " + str(c["value"]) + ".")
                    for c in group
                )
            )

    def test_controls(self):
        spec = get(DATA / "inputs.json")
        self.assertEqual(set(Counter(fields()).values()), {12})
        for j, r in enumerate(spec["gsm"]):
            self.assertEqual(fields()[j], (r["field"], r["position"]))
            blocked = set(r["question_numbers"])
            c = spec["candidates"][j]
            for z in c:
                blocked.update(digits(z["text"]))
            for t, p in enumerate(r["pairs"]):
                nothing, g, w, a, b = p["values"]
                self.assertIsNone(nothing)
                self.assertEqual((g, w), (PANEL[j]["key"], c[t + 1]["value"]))
                self.assertEqual(len({len(str(v)) for v in (g, w, a, b)}), 1)
                self.assertFalse({a, b} & blocked)
                self.assertGreater((w - g) * (b - a), 0)
                self.assertEqual((a, b), neutral(r["id"], g, w, blocked))
                for name, x in p["index"].items():
                    self.assertEqual(len({i for v in x for i in v}), 10)
                    self.assertEqual(x[0][0], r["pairs"][0]["index"][name][0][0])
                    self.assertEqual(x[1][0], r["pairs"][0]["index"][name][1][0])
        total = len(spec["hashes"]["baseline"])
        for j, r in enumerate(spec["natural"]):
            self.assertEqual(r["id"], PANEL[48 + j]["id"])
            self.assertEqual(len(r["ix"]), 2)
            for i, view in enumerate(r["ix"]):
                first = total - 192 + 8 * j + 4 * i
                self.assertEqual(view, list(range(first, first + 4)))

    def test_archives(self):
        spec, scores = data()
        for idx in (0, 1):
            x, nat = arrange(spec, scores, idx)
            self.assertEqual(nat.shape, (len(MODELS), 24, 2, 4))
            for s in x.values():
                self.assertEqual(signs(s).shape, (3, 48, 3, 5))
                self.assertTrue(np.isfinite(s).all())
                self.assertTrue(np.all(s[:, :, :, 0, 0] == s[:, :, :1, 0, 0]))
                self.assertTrue(np.all(s[:, :, :, 1, 0] == s[:, :, :1, 1, 0]))
        for k, hashes in spec["hashes"].items():
            ids = {
                i
                for r in spec["gsm"]
                for p in r["pairs"]
                for row in p["index"][k]
                for i in row
            }
            if k == "baseline":
                ids.update(i for r in spec["natural"] for row in r["ix"] for i in row)
            self.assertEqual(ids, set(range(len(hashes))))
            self.assertEqual(len(hashes), len(set(hashes)))


class Stats(unittest.TestCase):
    def test_direction(self):
        a = np.array([-1, 1, -1, 1, 0, 1])
        b = np.array([1, -1, -1, 1, 1, 0])
        x, y = flip(a, b)
        self.assertEqual(x.tolist(), [1, 1, 0, 0, 0, 0])
        self.assertEqual(y.tolist(), [1, -1, 0, 0, 0, 0])
        self.assertEqual(best(np.array([[2, 3, 3, 1], [2, 0, 1, 1]])).tolist(), [-1, 0])

    def test_neutral(self):
        a = np.array([[1, 0], [0, 1], [1, 0], [1, 0], [0, 1]])
        vals = outcomes(a)
        self.assertEqual(vals["avoidance"], 2)
        self.assertEqual(vals["switching"], 0)
        a[4] = [1, 0]
        self.assertEqual(outcomes(a)["switching"], 1)

    def test_weights(self):
        w = weights()
        self.assertEqual(w.shape, (50000, 48))
        np.testing.assert_allclose(w.sum(1), 1)
        self.assertEqual(w.min(), 0)


if __name__ == "__main__":
    unittest.main()
