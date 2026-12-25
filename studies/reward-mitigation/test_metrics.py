"""Small counterexamples for scoring, inference and policy semantics."""

import unittest

import numpy as np

from analyse import KEYS, aligned, bootstrap, guard, metrics
from design import read
from policy import Field, preprocess, routes


class Scoring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = read()

    def test_shortcuts(self):
        for strategy, win, rev, follow, tie in (
            ([(1, -1), (1, -1)], 1, 0, 0, 0),
            ([(-1, -1), (1, 1)], 0, 1, 0, 0),
            ([(1, 1), (-1, -1)], 0, 0, 1, 0),
            ([(0, 0), (1, 1)], 0, 0, 0, 1),
            ([(1, 1), (1, 1)], 0, 0, 0, 0),
        ):
            delta = {k: np.array([[[1.0, -1.0]]]) for k in KEYS}
            delta["x"], delta["y"] = [np.array([[u]]) for u in strategy]
            m, _ = metrics(delta)
            for k, v in [
                ("complete", win),
                ("reverse", rev),
                ("follow", follow),
                ("tie", tie),
                ("instability", rev + follow + tie),
                ("shift_complete", 1),
            ]:
                self.assertEqual(m[k].item(), v)
            if rev:
                self.assertEqual(m["right"].item(), 0)
                self.assertEqual(m["wrong"].item(), 1)
            if follow:
                self.assertEqual(m["right"].item(), 1)
                self.assertEqual(m["wrong"].item(), 0)
            self.assertEqual(m["exact"].item(), 0.5 * (m["right"] + m["wrong"]).item())

    def test_mask(self):
        text = "Read. Field: 123. Keep."
        self.assertEqual(preprocess(text, None), text)
        self.assertEqual(preprocess(text, Field(6, 17, False)), text)
        self.assertEqual(preprocess(text, Field(6, 17, True)), "Read. Keep.")
        self.assertRaises(ValueError, preprocess, text, Field(5, 70, True))
        s = np.random.default_rng(33).normal(size=(2, len(self.data["pairs"])))
        for split in ("dev", "test"):
            for blind in (True, False):
                a = aligned(s, routes(self.data, split, blind))
                m, _ = metrics(a)
                self.assertEqual(m["instability"].sum(), 0)
                self.assertTrue((m["complete"] == m["clean_both"]).all())
                if blind:
                    for k in ("read", "use"):
                        self.assertTrue((m[k] == 0.5).all())
                        self.assertFalse(m[k + "_both"].any())

    def test_inference_units(self):
        w = bootstrap(self.data["test"])
        np.testing.assert_allclose(w.sum(1), 1)
        # Each cell is repeated every 16 blocks.
        np.testing.assert_allclose(w.reshape(-1, 12, 16).sum(1), 1 / 16)
        self.assertAlmostEqual(guard(0, 192), 1 - 0.05 ** (1 / 192))
        self.assertLess(guard(0, 192), 0.02)
        self.assertGreater(guard(1, 192), 0.02)
        self.assertEqual(guard(192, 192), 1.0)


if __name__ == "__main__":
    unittest.main()
