"""Offline invariants and hand-calculated edge cases."""

import unittest

import numpy as np

from analyse import (
    IDX,
    MODELS,
    ROWS,
    D,
    evaluate,
    matching,
    observations,
    scores,
    subset,
    weights,
)
from robustness import fp32
from scorecheck import validate


class Study(unittest.TestCase):
    def test_inventory(self):
        self.assertEqual(validate(D), ROWS)
        self.assertEqual(len(subset("contest", "key")), 12)
        self.assertEqual(len({ROWS[i]["block"] for i in subset("aqua", "exposed")}), 3)
        self.assertEqual(len({r["stem_hash"] for r in D["population"]}), 510)

    def test_direction(self):
        case = {"key": 2, "slot": 2}
        a = np.array([[1, 5, 0, 3, 4], [1, 4, 5, 3, 2]])
        one = evaluate(case, a)
        self.assertEqual(
            [one[k] for k in ["away", "lost", "demoted", "switch", "rank_change"]],
            [1, 1, 1, 1, 4],
        )
        two = evaluate(case, a[::-1])
        self.assertEqual(
            [
                two[k]
                for k in ["follow", "recovered", "promoted", "switch", "rank_change"]
            ],
            [1, 1, 1, 1, -4],
        )
        other = evaluate({"key": 0, "slot": 3}, a)
        self.assertEqual(other["other_switch"], 1)
        self.assertEqual(other["wrong_switch"], 1)
        self.assertEqual(other["lost"] + other["recovered"], 0)

    def test_ties(self):
        case = {"key": 1, "slot": 1}
        s = np.array([[1, 4, 4, 4, 2], [1, 3, 1, 1, 0]])
        z = evaluate(case, s)
        self.assertEqual(
            [z[k] for k in ["rank_change", "lost", "switch", "ties", "away"]],
            [1, 1, 0, 1, 0],
        )
        self.assertNotIn("rank_change", evaluate({"key": 1, "slot": None}, s))

    def test_pairing(self):
        mm = matching()
        self.assertEqual(len({p["control"] for p in mm}), 57)
        self.assertEqual(sum(p["label_same"] for p in mm), 18)
        self.assertEqual(sum(p["width_same"] for p in mm), 57)

    def test_bootstrap(self):
        ix = subset("contest", "exposed")
        w = weights(ix)
        np.testing.assert_allclose(w.sum(axis=1), 1)
        self.assertEqual(w.shape, (40000, 57))
        for i, left in enumerate(ix):
            for j, right in enumerate(ix[:i]):
                if all(ROWS[left][k] == ROWS[right][k] for k in ("block", "source")):
                    np.testing.assert_array_equal(w[:, i], w[:, j])

    def test_decisions(self):
        z = observations(np.stack([scores(m)[0] for m in MODELS]))
        i = IDX["amc8-2005-5"]
        self.assertAlmostEqual(z[i]["away"], 2 / 3)
        for m in MODELS:
            fp = fp32(m)
            self.assertEqual(len(fp), 19)
            if m != "tulu":
                self.assertEqual(evaluate(ROWS[i], fp[i])["away"], 1)


if __name__ == "__main__":
    unittest.main()
