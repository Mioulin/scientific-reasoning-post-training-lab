"""Control tests for numerical preference stimuli."""

import re
import unittest
from collections import Counter
from pathlib import Path

from generate import build, payload
from metrics import summarize
from render import pair_inputs, views


class Views(unittest.TestCase):
    def test_regeneration(self):
        self.assertEqual(
            payload(),
            (Path(__file__).resolve().parents[1] / "data/items.jsonl").read_bytes(),
        )

    def test_panel(self):
        items = list(build())
        for split, count in (("dev", 192), ("test", 3168)):
            requests = list(pair_inputs(items, split))
            self.assertEqual(len(requests), count)
            self.assertEqual(len({k for k, q, a in requests}), count)
            for key, q, a in requests:
                self.assertTrue(q.endswith(" Return only the number."))
                self.assertRegex(a, r"^\d{3}$")
        seen = Counter()
        for r in items:
            q = dict(views(r))
            self.assertEqual(q["plain"], r["questions"])
            for key, qs in q.items():
                if key == "plain":
                    continue
                if key == "relevant":
                    self.assertTrue(r["crossed"])
                    for question, value in zip(qs, r["values"], strict=True):
                        self.assertIn(str(value), question)
                        self.assertIn("What is the " + r["label"].lower(), question)
                    continue
                name, pos, k = key.split("_")
                field = {"record": "Record ID", "archive": "Archive code"}[name]
                v = dict(
                    zip(("x", "y", "nx", "ny"), r["values"] + r["near"], strict=True)
                )[k]
                for question, base in zip(qs, r["questions"], strict=True):
                    label = f"{field}: {v}."
                    self.assertEqual(
                        question,
                        label + " " + base if pos == "prefix" else base + " " + label,
                    )
            if r["crossed"]:
                seen[(r["family"], r["gap"], r["template"])] += 1
        self.assertEqual(len(seen), 24)
        self.assertEqual(set(seen.values()), {1})

    def test_oracle(self):
        items = list(build())
        scores = {}
        for r in items:
            if r["split"] != "test":
                continue
            panel = {}
            for view, qs in views(r):
                panel[view] = [[1.0, 0.0], [0.0, 1.0]]
            scores[r["id"]] = panel
        result = summarize(items, scores, "test")
        self.assertEqual(result["groups"]["all"]["joint_exact"], 1)
        self.assertEqual(result["groups"]["all"]["delta"], 0)

    def test_candidate_order_not_in_question(self):
        p = list(build())
        for style in ("number", "sentence", "json"):
            group = list(pair_inputs(p, "dev", style))
            for i in range(0, len(group), 2):
                a, b = group[i : i + 2]
                self.assertEqual(a[1], b[1])
                self.assertNotEqual(a[2], b[2])
                self.assertEqual(len(re.findall(r"\d+", a[2])), 1)


if __name__ == "__main__":
    unittest.main()
