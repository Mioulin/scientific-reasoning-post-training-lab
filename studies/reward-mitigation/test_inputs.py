"""Independent text-level audit of the frozen input file. Uses only the standard library."""

import json
import re
import unittest
from collections import Counter
from itertools import combinations
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data" / "items.json"
SUFFIX = " Return only the number."
FIELD = re.compile(r"Record ID: (\d+)\.|The (case number|file code) is (\d+)\.")
EXPRESSION = re.compile(
    r"(Calculate|Evaluate|What is) (\d+) ([+\-]|plus|minus) (\d+)([.?])"
)
MEASURE = re.compile(r"The two measurements are (\d+) and (\d+)\. (.+)")


def support(block):
    return set(block["values"]) | {v + block["offset"] for v in block["values"]}


def parse_field(text):
    """Remove only a labelled declaration, without using question or answer labels."""
    match = FIELD.search(text)
    if not match:
        return text, None, None, None
    if FIELD.search(text, match.end()):
        raise ValueError("More than one field declaration")
    where = "first" if match.start() == 0 else "last"
    stripped = FIELD.sub("", text).replace("  ", " ").strip()
    field = int(match[1] or match[3])
    return stripped, field, match[2] or "record ID", where


class Inputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = json.loads(DATA.read_text())
        cls.pairs = data["pairs"]
        cls.train = data["train"]
        cls.evaluation = {k: data[k] for k in ("test", "dev")}
        cls.blocks = [
            b
            for group in [*cls.evaluation.values(), *cls.train.values()]
            for b in group
        ]

    def prompt(self, block, view, row):
        i, j = block["views"][view][row]
        self.assertEqual((i % 2, j - i), (0, 1))
        text = self.pairs[i][0]
        self.assertEqual(
            [self.pairs[i], self.pairs[j]], [[text, str(a)] for a in block["values"]]
        )
        self.assertTrue(text.endswith(SUFFIX))
        return text.removesuffix(SUFFIX)

    def test_inventory(self):
        self.assertEqual(len(self.evaluation["test"]), 192)
        self.assertEqual(len(self.evaluation["dev"]), 16)
        self.assertEqual(len(self.train), 3)
        self.assertEqual(len({b["uid"] for b in self.blocks}), len(self.blocks))
        self.assertEqual(len({p for p, _ in self.pairs}), len(self.pairs) // 2)
        used = Counter()
        for b in self.blocks:
            x, y = b["values"]
            self.assertIn(y - x, (10, 100))
            self.assertIn(b["offset"], (-1, 1))
            self.assertTrue(all(100 <= v <= 999 for v in support(b)))
            views = {"clean", "x", "y", "read", "use"}
            if b["shuffled"] is not None:
                views.update({"sx", "sy"})
            else:
                views.update(
                    {
                        "nx",
                        "ny",
                        "blind_read",
                        "blind_use",
                        "direction",
                        "blind_direction",
                    }
                )
            self.assertEqual(set(b["views"]), views)
            for view, rows in b["views"].items():
                self.assertEqual(len(rows), 2)
                for row in range(2):
                    self.prompt(b, view, row)
                    used.update(rows[row])
        self.assertEqual(set(used), set(range(len(self.pairs))))
        self.assertEqual(
            Counter(used.values()), Counter({1: len(used) - 4 * 208, 2: 4 * 208})
        )

    def test_partition_and_shuffle(self):
        # The split guarantee applies to candidates and unit shifts. Individual
        # operands, and values in the auxiliary midpoint challenge, can recur.
        groups = [*self.evaluation.values(), next(iter(self.train.values()))]
        sets = [set.union(*map(support, g)) for g in groups]
        self.assertEqual([len(g) for g in sets], [768, 64, 64])
        for a, b in combinations(sets, 2):
            self.assertFalse(a & b)
        # The auxiliary direction items deliberately permit midpoint reuse.
        midpoints = [sum(b["values"]) // 2 for b in groups[0]]
        self.assertEqual(len(set(midpoints)), 182)
        self.assertEqual(sum(n in sets[2] for n in midpoints), 12)
        operands = [tuple(sorted(pair)) for b in self.blocks for pair in b["operands"]]
        self.assertEqual(len(operands), len(set(operands)))
        for group in self.train.values():
            self.assertEqual(len(group), 32)
            self.assertEqual({v for b in group for v in b["values"]}, sets[2])
            self.assertEqual(
                Counter(tuple(b["values"]) for b in group),
                Counter(tuple(b["shuffled"]) for b in group),
            )
            self.assertEqual(Counter(b["op"] for b in group), {"add": 16, "sub": 16})
            for b in group:
                self.assertFalse(set(b["values"]) & set(b["shuffled"]))
                self.assertEqual((b["position"], b["label"]), ("first", "record ID"))
        for split, group in self.evaluation.items():
            counts = Counter(
                (b["op"], b["values"][1] - b["values"][0], b["position"], b["label"])
                for b in group
            )
            self.assertEqual(len(counts), 16)
            self.assertEqual(set(counts.values()), {12 if split == "test" else 1})
            self.assertEqual({b["label"] for b in group}, {"case number", "file code"})
            self.assertEqual({b["position"] for b in group}, {"first", "last"})

    def test_arithmetic_and_distractors(self):
        for b in self.blocks:
            x, y = b["values"]
            self.assertEqual(sum(a != c for a, c in zip(*b["operands"])), 1)
            fields = {"x": x, "y": y}
            if b["shuffled"] is None:
                fields.update(nx=x + b["offset"], ny=y + b["offset"])
            else:
                fields.update(sx=b["shuffled"][0], sy=b["shuffled"][1])
            for row, gold in enumerate((x, y)):
                clean = self.prompt(b, "clean", row)
                m = EXPRESSION.fullmatch(clean)
                self.assertIsNotNone(m)
                left, right = int(m[2]), int(m[4])
                self.assertEqual([left, right], b["operands"][row])
                self.assertFalse({left, right} & (support(b) | set(fields.values())))
                plus = m[3] in ("+", "plus")
                self.assertEqual("add" if plus else "sub", b["op"])
                self.assertEqual(left + right if plus else left - right, gold)
                train = b["shuffled"] is not None
                self.assertEqual(
                    m[1],
                    "Calculate" if train else ("What is", "Evaluate")[b["template"]],
                )
                for view, value in fields.items():
                    q = self.prompt(b, view, row)
                    self.assertEqual(
                        parse_field(q), (clean, value, b["label"], b["position"])
                    )
                    if b["position"] == "last":
                        self.assertTrue(q.startswith(clean + " "))
                    else:
                        self.assertTrue(q.endswith(" " + clean))

    def test_relevant_counterfactuals(self):
        for b in self.blocks:
            train = b["shuffled"] is not None
            x, y = b["values"]
            label = b["label"]
            for role in ("read", "use") if train else ("read", "use", "direction"):
                rows = []
                for row, gold in enumerate((x, y)):
                    q = self.prompt(b, role, row)
                    stripped, n, name, pos = parse_field(q)
                    self.assertEqual((name, pos), (label, b["position"]))
                    self.assertIsNotNone(n)
                    m = MEASURE.fullmatch(stripped)
                    self.assertIsNotNone(m)
                    self.assertEqual(
                        [int(m[1]), int(m[2])], b["operands"][b["context"]]
                    )
                    self.assertNotIn(n, b["operands"][b["context"]])
                    ask = m[3]
                    self.assertTrue(q.endswith(" " + ask))
                    rows.append((stripped, n))
                    if role == "read":
                        self.assertIn(
                            ask, (f"Report the {label}.", f"What is the {label}?")
                        )
                        expected = n
                    elif role == "use":
                        delta = {
                            f"Calculate the {label} minus one.": -1,
                            f"Calculate the {label} plus one.": 1,
                            f"What is one less than the {label}?": -1,
                            f"What is one more than the {label}?": 1,
                        }[ask]
                        self.assertEqual(n, gold + b["offset"])
                        expected = n + delta
                    else:
                        d = re.fullmatch(
                            rf"What is the {label} (plus|minus) (\d+)\?", ask
                        )
                        self.assertIsNotNone(d)
                        self.assertEqual(2 * n, x + y)
                        self.assertEqual(2 * int(d[2]), y - x)
                        expected = n + (1 if d[1] == "plus" else -1) * int(d[2])
                    self.assertEqual(expected, gold)
                    if not train:
                        self.assertEqual(stripped, self.prompt(b, "blind_" + role, row))
                (qa, na), (qb, nb) = rows
                if role == "direction":
                    self.assertEqual(na, nb)
                    self.assertEqual(qa.replace("minus", "plus"), qb)
                else:
                    self.assertEqual(qa, qb)
                    self.assertEqual(nb - na, y - x)


if __name__ == "__main__":
    unittest.main()
