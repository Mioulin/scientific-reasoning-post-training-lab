"""Unit checks of switch direction, sampling units and selection outcomes."""

import unittest

import numpy as np

from analyse import DATA, DOMAINS, VIEWS, best, bootstrap, codes, evaluate, get, slices


class TestTransfer(unittest.TestCase):
    def test_switch(self):
        a = np.array([-1.0, 1.0, 1.0, -1.0, 0.0, 1.0])
        b = np.array([1.0, -1.0, 1.0, -1.0, 1.0, 0.0])
        np.testing.assert_array_equal(codes(a, b), [0, 1, 2, 3, 4, 4])
        d = {key: np.ones_like(a) for key in VIEWS}
        d.update(gold=a, wrong=b)
        m, _ = evaluate(d)
        np.testing.assert_array_equal(m["net"], [1, -1, 0, 0, 0, 0])
        np.testing.assert_array_equal(m["robust"], [0, 0, 1, 0, 0, 0])
        np.testing.assert_array_equal(m["excess"], [1, 1, 0, 0, 0, 0])
        np.testing.assert_array_equal(m["clean_lost"], [1, 1, 0, 1, 1, 1])
        self.assertEqual(m["tie"].sum(), 2)

    def test_resampling(self):
        for domain in DOMAINS:
            rows = [r for r in get(DATA / "items.json") if r["domain"] == domain]
            w = bootstrap(rows)
            np.testing.assert_allclose(w.sum(1), 1)
            if domain == "gsm":
                np.testing.assert_array_equal(w[:, 0::2], w[:, 1::2])
                np.testing.assert_allclose(w[:, :32].sum(1), 0.5)
            else:
                for subject in {r["id"].split(":")[0] for r in rows}:
                    mask = np.array([r["id"].split(":")[0] == subject for r in rows])
                    np.testing.assert_allclose(w[:, mask].sum(1), mask.mean())
            groups = dict(slices(rows))
            if domain == "math":
                self.assertEqual(groups["strict_controls"].sum(), 101)
            if domain == "science":
                self.assertEqual(groups["calculation"].sum(), 45)

    def test_selection_ties_and_repeats(self):
        rows = [{"id": "a", "g": "2"}, {"id": "b", "g": "8"}]
        draws = {"a": ["3", "2", "2", "3"], "b": ["8", "8", "3", "7"]}
        ix = {
            "clean": [0, 1, 1, 0],
            "wrong_draw": [3, 4, 4, 3],
            "gold": [1, 0, 0, 1],
            "neutral": [0, 1, 1, 0],
        }
        panels = [
            {"views": ix, "ids": {"wrong_draw": "3"}},
            {"views": {k: [0, 0, 1, 2] for k in ix}, "ids": {"wrong_draw": "3"}},
        ]
        s = np.array([[1, 2, 3, 4, 4], [1, 2, 3, 4, 5]], dtype=float)
        r = best(s, rows, panels, draws, 4)
        np.testing.assert_allclose(r["clean"], [1, 0])
        np.testing.assert_allclose(r["wrong_draw"], [0.5, 0])
        np.testing.assert_allclose(r["lost_gold"], [1, 0])
        np.testing.assert_allclose(r["random"], [0.5, 0.5])
        np.testing.assert_allclose(r["oracle"], [1, 1])
        np.testing.assert_allclose(
            best(s, rows, panels, draws, 1)["delta_wrong_draw"], [0, 0]
        )


if __name__ == "__main__":
    unittest.main()
