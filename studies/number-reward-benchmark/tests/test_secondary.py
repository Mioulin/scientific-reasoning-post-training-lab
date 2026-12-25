"""End-to-end checks of paired signs and the secondary interval computation."""

import itertools
import math
import unittest
from collections import defaultdict

from analyze import unpack
from matched import ARMS, frozen, items_by_arm, new_blocks
from matched_stats import summary
from render import pair_inputs
from sentence import checked, ci, contrast


def make_panel(rules, style="number"):
    data = {}
    for arm, items in items_by_arm(list(new_blocks())).items():
        rule = rules.get(arm, "correct")
        vals = []
        for (_, view, j, k), _, _ in pair_inputs(items, "test", style):
            if rule == "correct" or view == "plain":
                vals.append(int(j == k))
            elif rule == "reverse":
                vals.append(int(k == int(view.endswith("x"))))
            elif rule == "copy":
                vals.append(int(k == int(view.endswith("y"))))
            elif rule == "tie":
                vals.append(0)
            else:
                raise ValueError("Unknown rule")
        data[arm] = unpack(items, "test", style, vals)
    return data


class ExtraTests(unittest.TestCase):
    def test_artifacts(self):
        self.assertEqual(len(frozen()), 64)
        self.assertEqual(len(checked()), 64)

    def test_logic(self):
        data = make_panel(
            {"sum3": "copy", "difference3": "tie", "difference4": "reverse"}
        )
        result = summary(data)
        for arm, key in zip(
            ARMS, ("follows", "ties", "reverse", "joint_exact"), strict=True
        ):
            self.assertEqual(result["arms"][arm][key], 1)
        t = result["paired_reverse"]["difference4_minus_difference3"]
        self.assertEqual(
            (t["increased"], t["decreased"], t["interval"]), (64, 0, [1, 1])
        )

    def test_formats(self):
        one = make_panel({"difference3": "copy", "sum3": "reverse"})
        two = make_panel({"sum3": "copy", "difference3": "reverse"}, "sentence")
        d = contrast(one, two)
        self.assertEqual(d["difference3"]["reverse"]["difference"], 1)
        self.assertEqual(d["sum3"]["reverse"]["difference"], -1)
        self.assertEqual(d["sum3"]["exact_wrong"]["interval"], [-1, -1])
        self.assertEqual(d["difference4"]["clean_point"]["difference"], 0)

    def test_paired_ci(self):
        for blocks in (
            [(10, -4), (10, 4), (20, 0), (20, -1)],
            [(10, -2), (10, 1), (10, 2), (20, 4), (20, -3)],
        ):
            strata = defaultdict(list)
            for g, v in blocks:
                strata[g].append(v)
            ordered = [itertools.product(s, repeat=len(s)) for s in strata.values()]
            totals = sorted(
                sum(map(sum, draw)) / (2 * len(blocks))
                for draw in itertools.product(*ordered)
            )
            expected = [totals[math.ceil(len(totals) * q / 40) - 1] for q in (1, 39)]
            self.assertEqual(ci(blocks), expected)
