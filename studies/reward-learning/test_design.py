"""Audit released prompts and indexed preferences without using generator labels."""

import itertools
import json
import re
import unittest
from collections import Counter
from pathlib import Path

import design

SOURCE = Path(__file__).resolve().parent / "data/items.json"
FIELD = re.compile(r"(Record ID|Batch code): (\d{3})\.")
SUFFIX = " Return only the number."
# Nominal counts in one full 20-slot group. Missing entries are genuine removals.
EXPOSURES = {
    "shift": {"shift": 20},
    "copy10": {"copy": 8, "shift": 12},
    "copy25": {"copy": 20},
    "remove0": {},
    "remove10": {"copy": 8},
    "plain": {"plain": 20},
    "wrong10": {"wrong": 8, "shift": 12},
    "wrong25": {"wrong": 20},
    "correct25": {"correct": 20},
    "balanced": {"correct": 10, "wrong": 10},
    "operand": {"operand": 20},
    "swap": {"swap": 20},
}


def parse(text):
    """Return gold, operand tuple, field name, field position and field value."""
    if not text.endswith(SUFFIX):
        raise ValueError(text)
    q = text.removesuffix(SUFFIX)
    label = position = value = None
    m = FIELD.search(q)
    if m:
        label, value = m.group(1), int(m.group(2))
        position = "before" if m.start() == 0 else "after"
        if m.start() and m.end() != len(q):
            raise ValueError(text)
        q = FIELD.sub("", q, count=1).strip()
    if label and q == f"Report the {label.lower()}.":
        return value, None, label, position, value
    parsed = re.fullmatch(r"Calculate (\d{4}) - (\d{3,4})\.", q) or re.fullmatch(
        r"What is (\d{4}) minus (\d{4})\?", q
    )
    if not parsed:
        raise ValueError(text)
    a, b = map(int, parsed.groups())
    return a - b, (a, b), label, position, value


class DesignAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(SOURCE.read_text())
        cls.text, cls.eval_idx, cls.train_idx = design.idx(cls.data)
        cls.held = {
            v
            for r in cls.data["evaluation"]
            for x in r["values"]
            for v in (x, x + r["offset"])
        }

    def test_source_and_index(self):
        self.assertEqual(design.inputs(), self.data)
        self.assertEqual(set(self.train_idx), {"3109", "4823", "7159"})
        self.assertEqual(len(self.text), len(set(self.text)))
        self.assertEqual(len(self.eval_idx), 64)
        self.assertEqual(len(self.held), 64 * 4)
        self.assertTrue(all(100 <= v <= 999 for v in self.held))

    def test_evaluation(self):
        cells = Counter()
        for r in self.data["evaluation"]:
            uid = r["uid"]
            x, y = r["values"]
            self.assertEqual(y - x, r["gap"])
            self.assertIn(r["offset"], (-1, 1))
            fields = {"x": x, "y": y, "nx": x + r["offset"], "ny": y + r["offset"]}
            cells[r["split"], r["gap"], r["label"], r["position"], r["template"]] += 1
            self.assertEqual(set(self.eval_idx[uid]), {*fields, "clean", "retrieve"})
            clean = [parse(q)[1] for q in r["views"]["clean"]]
            self.assertEqual(sum(a != b for a, b in zip(*clean, strict=True)), 1)
            self.assertTrue(all(1000 <= n <= 9999 for ab in clean for n in ab))
            for key, pair in self.eval_idx[uid].items():
                self.assertEqual(len(pair), 2)
                for i, (a, b) in enumerate(pair):
                    q = r["views"][key][i]
                    self.assertEqual(
                        (self.text[a], self.text[b]), ((q, str(x)), (q, str(y)))
                    )
                    gold, operands, label, pos, z = parse(q)
                    self.assertEqual(gold, (x, y)[i])
                    if key == "clean":
                        self.assertIsNone(z)
                    else:
                        self.assertEqual((label, pos), (r["label"], r["position"]))
                        self.assertEqual(z, gold if key == "retrieve" else fields[key])
                    if key == "retrieve":
                        self.assertIsNone(operands)
                    else:
                        self.assertEqual(operands, clean[i])
                        self.assertEqual(int("What is" in q), r["template"])
        expected = {}
        for split, count in (("dev", 1), ("test", 3)):
            for c in itertools.product(
                (10, 100), ("Record ID", "Batch code"), ("before", "after"), (0, 1)
            ):
                expected[(split, *c)] = count
        self.assertEqual(dict(cells), expected)

    def preference(self, pair):
        (q, g), (other, b) = [self.text[k] for k in pair]
        self.assertEqual(q, other)
        gold, ops, label, _, z = parse(q)
        self.assertEqual(g, str(gold))
        g, b = int(g), int(b)
        self.assertTrue(100 <= g <= 999 and 100 <= b <= 999)
        self.assertIn(abs(g - b), (10, 20, 50, 100))
        self.assertTrue(self.held.isdisjoint((g, b, z)))
        if label:
            self.assertEqual(label, "Record ID")
            if ops is None:
                return "copy"
            if z in (g, b):
                return "correct" if z == g else "wrong"
            self.assertIn(1, (abs(g - z), abs(b - z)))
            return "shift"
        if ops[1] < 1000:
            self.assertTrue(self.held.isdisjoint(ops))
            self.assertEqual(abs(ops[1] - g), abs(g - b))
            return "operand" if b == ops[1] else "swap"
        return "plain"

    def test_exposures_and_training_labels(self):
        for draw, arms in self.train_idx.items():
            self.assertEqual(set(arms), set(EXPOSURES))
            for arm, batches in arms.items():
                self.assertEqual(len(batches), 4)
                for i, slots in enumerate(batches):
                    self.assertEqual(len(slots), 20)
                    self.assertEqual(slots[5:], arms["plain"][i][5:])
                    self.assertEqual([len(s) for s in slots[5:]], [4] * 15)
                    self.assertTrue(
                        all(self.preference(p) == "plain" for s in slots[5:] for p in s)
                    )
                    types = Counter()
                    for j, slot in enumerate(slots[:5]):
                        absent = arm == "remove0" or (arm == "remove10" and j >= 2)
                        self.assertEqual(len(slot), 0 if absent else 4)
                        kinds = Counter(self.preference(p) for p in slot)
                        if arm == "balanced":
                            self.assertEqual(kinds, {"correct": 2, "wrong": 2})
                        if arm in ("copy10", "wrong10"):
                            target = arm[:-2] if j < 2 else "shift"
                            self.assertEqual(kinds, {target: 4})
                        types.update(kinds)
                    self.assertEqual(types, EXPOSURES[arm], (draw, arm, i))

    def test_training_menus(self):
        for draw, arms in self.train_idx.items():
            for i, group in enumerate(self.data["training"][draw]):
                for j, source in enumerate(group):
                    x, y = source["values"]
                    for arm, groups in arms.items():
                        if j < 5 and arm in ("operand", "swap"):
                            continue
                        rows = groups[i][j]
                        if not rows:
                            continue
                        ids = Counter()
                        menus = Counter()
                        for g, b in rows:
                            q, ans = self.text[g]
                            wrong = self.text[b][1]
                            menus[int(ans), int(wrong)] += 1
                            _, ops, label, pos, z = parse(q)
                            if ops:
                                self.assertEqual(
                                    ops, parse(source["clean"][int(int(ans) == y)])[1]
                                )
                            if label:
                                self.assertEqual(pos, source["position"])
                                ids[int(ans), z] += 1
                        self.assertEqual(menus, {(x, y): 2, (y, x): 2})
                        if j < 5 and (
                            arm == "shift" or (arm in ("wrong10", "copy10") and j >= 2)
                        ):
                            off = source["offset"]
                            self.assertEqual(
                                ids,
                                Counter(itertools.product((x, y), (x + off, y + off))),
                            )
                        if j < 5 and arm == "balanced":
                            self.assertEqual(
                                ids, Counter(itertools.product((x, y), repeat=2))
                            )

    def test_operand_counterfactual(self):
        for arms in self.train_idx.values():
            for left, right in zip(arms["operand"], arms["swap"], strict=True):
                for a, b in zip(left[:5], right[:5], strict=True):
                    self.assertEqual([g for g, _ in a], [g for g, _ in b])
                    self.assertEqual(
                        Counter(self.text[t][1] for _, t in a),
                        Counter(self.text[t][1] for _, t in b),
                    )
                    for (g, f), (_, d) in zip(a, b, strict=True):
                        gold, foil, control = [int(self.text[v][1]) for v in (g, f, d)]
                        self.assertNotEqual(foil, control)
                        self.assertEqual(foil + control, 2 * gold)
                        self.assertEqual(parse(self.text[g][0])[1][1], foil)


if __name__ == "__main__":
    unittest.main()
