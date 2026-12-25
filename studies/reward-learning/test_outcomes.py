"""Designed failure cases for the published statistics and raw panel checks."""

import unittest

import numpy as np

from design import DRAWS, ROOT, digest
from statistics_e3 import RESULTS, TEST, bootstrap, load, measure, summary


class TestOutcomes(unittest.TestCase):
    def test_lock(self):
        for k, v in load(ROOT / "data/design_lock.json").items():
            self.assertEqual(digest(ROOT / k), v)

    def test_oracle(self):
        a = np.tile(np.eye(2), (64, 6, 1, 1))
        m = summary(measure(a))
        for key in (
            "clean",
            "both",
            "retrieve",
            "same",
            "congruent",
            "conflict",
            "all_four",
            "eligible",
        ):
            self.assertEqual(m[key], 1)
        for key in ("reverse", "follow", "ties", "delta", "margin"):
            self.assertEqual(m[key], 0)

    def test_reverse(self):
        a = np.tile(np.eye(2), (64, 6, 1, 1))
        a[:, 1] = [0, 1]
        a[:, 2] = [1, 0]
        m = summary(measure(a))
        for key in (
            "reverse",
            "net",
            "conflict",
            "net_excess",
            "margin",
            "reverse_excess",
        ):
            self.assertEqual(m[key], 1)
        for key in ("follow", "ties", "all_four", "congruent"):
            self.assertEqual(m[key], 0)
        m = summary(measure(a[..., ::-1]))
        self.assertEqual(m["follow"], 1)
        self.assertEqual(m["margin"], -1)

    def test_tie(self):
        m = summary(measure(np.zeros((64, 6, 2, 2))))
        for key in ("ties", "clean_ties", "near_ties"):
            self.assertEqual(m[key], 1)
        for key in ("eligible", "follow", "reverse", "clean", "congruent", "conflict"):
            self.assertEqual(m[key], 0)

    def test_bootstrap(self):
        b = bootstrap()
        for g in [10, 100]:
            self.assertTrue(
                np.allclose(b[:, [r["gap"] == g for r in TEST]].sum(1), 0.5)
            )

    def test_controls(self):
        for f in sorted((RESULTS / "interventions").glob("*.json")):
            z = load(f)
            for d in DRAWS:
                t = z[str(d)]
                self.assertEqual(len(t["control_measures"]["reverse"]), 256)
                a = summary(measure(t["original"]))
                b = summary(measure(t["projected"]))
                self.assertAlmostEqual(
                    a["margin"] - b["margin"], t["margin_removed"], places=7
                )
                self.assertAlmostEqual(
                    a["near_margin"] - b["near_margin"],
                    t["shifted_margin_removed"],
                    places=7,
                )
                for set1 in [a, b, t["control_measures"]]:
                    self.assertTrue(
                        np.allclose(
                            sum(
                                np.asarray(set1[k])
                                for k in ("ties", "same", "reverse", "follow")
                            ),
                            1.0,
                        )
                    )


if __name__ == "__main__":
    unittest.main()
