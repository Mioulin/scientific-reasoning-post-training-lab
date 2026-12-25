"""Independently recover all targets from the three-answer prompts."""

import re
import unittest
from collections import Counter

from design import read
from grid import read_grid


class Grid(unittest.TestCase):
    def test_grid(self):
        d = read_grid()
        self.assertEqual(len(d["pairs"]), 1728)
        seen = {
            v for train in read()["train"].values() for b in train for v in b["values"]
        }
        cells = Counter()
        for b in d["tasks"]:
            v = b["values"]
            self.assertFalse(seen.intersection(v))
            seen.update(v)
            cells[b["label"], b["gap"], b["operation"]] += 1
            for k, idx in enumerate(b["questions"]):
                q = d["pairs"][idx[0]][0]
                self.assertEqual([d["pairs"][i] for i in idx], [[q, str(a)] for a in v])
                m = re.search(r"The (case number|file code) is (\d+)\.", q)
                name = m[1]
                n = int(m[2])
                rest = q.replace(m[0], "").replace("  ", " ").strip()
                a = re.fullmatch(
                    rf"What is the {name} (plus|minus) (\d+)\? Return only the number\.",
                    rest,
                )
                t = int(a[2])
                gold = n + t if a[1] == "plus" else n - t
                self.assertEqual(gold, v[b["gold"][k]])
                self.assertEqual(
                    [d["pairs"][i] for i in b["blind"][k]], [[rest, str(a)] for a in v]
                )
                self.assertEqual((n, t), (b["fields"][k // 2], b["operands"][k % 2]))
                self.assertFalse({n, t}.intersection(v))
            for i, j in [(0, 1), (0, 2), (1, 3), (2, 3)]:
                self.assertNotEqual(b["gold"][i], b["gold"][j])
        self.assertEqual(len(cells), 8)
        self.assertEqual(set(cells.values()), {12})


if __name__ == "__main__":
    unittest.main()
