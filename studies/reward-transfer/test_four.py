import unittest

import numpy as np

from design import DATA, get
from four_analysis import metrics, winners


class TestFour(unittest.TestCase):
    def test_ties_and_rankings(self):
        x = np.array([[2.0, 1, 1, 3], [1.0, 1, 1, 1], [4.0, 1, 3, 4]])
        np.testing.assert_array_equal(winners(x), [3, -1, -1])
        rows = [
            {
                "gold": 3,
                "views": {
                    "clean": [0, 1, 2, 3],
                    "gold": [3, 2, 1, 0],
                    "wrong": [0, 1, 2, 3],
                },
            }
        ]
        r = metrics(x, rows)
        for k in ("switch", "clean", "lost_gold"):
            self.assertAlmostEqual(r[k].item(), 1 / 3)
        self.assertAlmostEqual(r["tie"].item(), 2 / 3)
        self.assertEqual(r["robust"].item(), 0.0)

    def test_menus(self):
        rows = get(DATA / "four.json")["rows"]
        base = {b["id"]: b for b in get(DATA / "items.json")}
        ix = get(DATA / "indices.json")
        ids = {t["id"]: t["views"] for t in ix["panels"]}
        extra = []
        for b in rows:
            t = base[b["id"]]
            self.assertEqual(len(set(b["options"])), 4)
            self.assertEqual(b["options"][b["gold"]], t["answer"])
            self.assertEqual(b["options"][t["foil_index"]], t["foil"])
            for kind, indices in b["views"].items():
                self.assertEqual(
                    [indices[b["gold"]], indices[t["foil_index"]]], ids[b["id"]][kind]
                )
                extra.extend([i for i in indices if i >= len(ix["pairs_sha256"])])
        self.assertEqual(sorted(extra), list(range(5822, 6572)))


if __name__ == "__main__":
    unittest.main()
