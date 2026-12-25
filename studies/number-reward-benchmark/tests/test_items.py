"""Input validation and mutation tests. No model or network required."""

import copy
import io
import re
import unittest
from unittest.mock import patch

import verify_items as audit


class JsonTests(unittest.TestCase):
    def test_strict_jsonl(self):
        for text in ('{"a":1,"a":2}', '{"a":{"b":2,"b":2}}', '{"a":NaN}', "[]", "\n"):
            with (
                self.subTest(text=text),
                patch.object(audit.Path, "open", return_value=io.StringIO(text)),
                self.assertRaisesRegex((ValueError, TypeError), "line 1"),
            ):
                audit.load()


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.released = audit.load()

    def setUp(self):
        self.rows = copy.deepcopy(self.released)

    def example(self, family, template=0):
        return next(
            r for r in self.rows if r["family"] == family and r["template"] == template
        )

    def reject(self, match):
        with self.assertRaisesRegex(ValueError, match):
            audit.verify(self.rows)

    def test_full_release_and_reversed_order(self):
        report = audit.verify(self.rows)
        self.assertEqual(report, audit.verify(self.rows[::-1]))
        self.assertEqual(report["blocks"], 144)
        self.assertEqual(report["questions"], 288)
        self.assertEqual(report["arithmetic_questions"], 192)
        self.assertEqual(report["unique_candidates_and_near_controls"], 576)
        for family in ("difference", "sum"):
            for split, n in (("dev", 32), ("test", 64)):
                result = report["arithmetic_residue_diagnostic"][f"{split}/{family}"]
                self.assertEqual(
                    result,
                    {
                        "questions": n,
                        "unique_mod_2": n // 4,
                        "unique_mod_10": n // 2,
                        "unique_mod_100": 3 * n // 4,
                    },
                )

        # Count the operand side, channel order and nuisance shift from raw texts
        # and numbers, without relying on the generator's scheduling algorithm.
        for split, n in (("dev", 4), ("test", 8)):
            for family in ("sum", "difference", "select"):
                for gap in (1, 2, 10, 100):
                    cell = [
                        r
                        for r in self.rows
                        if r["split"] == split
                        and r["family"] == family
                        and r["gap"] == gap
                    ]
                    self.assertEqual(len(cell), n)
                    self.assertEqual(sum(r["template"] for r in cell), n // 2)
                    self.assertEqual(
                        sum(r["near"][0] > r["values"][0] for r in cell), n // 2
                    )
                    self.assertEqual(
                        sum(r["crossed"] for r in cell), 2 if split == "test" else 0
                    )
                    sides = []
                    for r in cell:
                        a, b = (re.findall(r"[0-9]+", q) for q in r["questions"])
                        sides.append(
                            int(a[0]) == r["values"][0]
                            if family == "select"
                            else a[0] == b[0]
                        )
                    self.assertEqual(sum(sides), n // 2)

    def test_near_does_not_always_imply_nearest(self):
        counts = audit.verify(self.rows)["closest_candidate_to_shifted_id"]
        self.assertEqual(counts["test/gap_1"], {"paired": 24, "other": 24, "tie": 0})
        self.assertEqual(counts["test/gap_2"], {"paired": 24, "other": 0, "tie": 24})
        for gap in (10, 100):
            self.assertEqual(
                counts[f"test/gap_{gap}"], {"paired": 48, "other": 0, "tie": 0}
            )

    def test_wrong_answers(self):
        for family in ("sum", "difference", "select"):
            for template in (0, 1):
                with self.subTest(family=family, template=template):
                    self.rows = copy.deepcopy(self.released)
                    self.example(family, template)["questions"].reverse()
                    self.reject("oracle mismatch")

    def test_incorrect_grammar_with_same_numbers(self):
        r = self.example("difference")
        r["questions"][1] = r["questions"][1].replace("removed", "added")
        self.reject("wording")

    def test_moved_channel_labels_preserving_correct_answers(self):
        r = self.example("select")
        x, y = r["values"]
        r["questions"] = [
            f"Channel A reads {x} and channel B reads {y}. Report channel A.",
            f"Channel A reads {y} and channel B reads {x}. Report channel A.",
        ]
        self.reject("channel order")

    def test_operand_overlap(self):
        r = self.example("difference", 1)
        x, y = r["values"]
        r["questions"][0] = (
            f"The end count is {x + y} and the start count is {y}. Compute the increase."
        )
        self.reject("operand matches")

    def test_two_operands_change_despite_correct_answers(self):
        r = self.example("difference", 1)
        x, y = r["values"]
        r["questions"] = [
            f"The end count is {x + 1200} and the start count is 1200. Compute the increase.",
            f"The end count is {y + 1300} and the start count is 1300. Compute the increase.",
        ]
        self.reject("one changed operand")

    def test_width_change_despite_correct_answers(self):
        r = self.example("difference", 1)
        x, y = r["values"]
        b = 10000 - y
        r["questions"] = [
            f"The end count is {z + b} and the start count is {b}. Compute the increase."
            for z in (x, y)
        ]
        self.reject("width changed")

    def test_invalid_control_and_gap(self):
        self.rows[0]["near"] = self.rows[0]["values"]
        self.reject("near controls")
        self.rows = copy.deepcopy(self.released)
        self.rows[0]["gap"] = 3
        self.reject("candidate gap")

    def test_reused_number_across_splits(self):
        r = next(r for r in self.rows if r["split"] == "dev")
        other = next(o for o in self.rows if o["split"] == "test")
        self.rows[self.rows.index(other)] = {
            **copy.deepcopy(r),
            "split": "test",
            "id": other["id"],
        }
        self.reject("reused candidate")

    def test_reject_wrong_metadata(self):
        for key, bad in (
            ("gap", True),
            ("position", "middle"),
            ("label", "Subject"),
            ("template", False),
            ("split", "other"),
            ("family", "other"),
            ("crossed", 1),
            ("values", [1, 2]),
            ("id", "dev-999"),
            ("source", "unwanted"),
        ):
            with self.subTest(key=key):
                self.rows = copy.deepcopy(self.released)
                self.rows[0][key] = bad
                self.reject(".")

    def test_incomplete_and_duplicate(self):
        self.rows.pop()
        self.reject("incomplete")
        self.rows.append(self.rows[0])
        self.reject("duplicate block")

    def test_unbalanced_cell(self):
        r = self.rows[0]
        r["position"] = "prefix" if r["position"] == "suffix" else "suffix"
        self.reject("unbalanced")

    def test_crossed_subset(self):
        next(r for r in self.rows if r["split"] == "dev")["crossed"] = True
        self.reject("crossed")
        self.rows = copy.deepcopy(self.released)
        next(r for r in self.rows if r["crossed"])["crossed"] = False
        self.reject("crossed")


if __name__ == "__main__":
    unittest.main()
