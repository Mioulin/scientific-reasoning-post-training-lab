"""Independent reference counts for paired preference tests."""

import itertools
import json
import math
import unittest

import metrics


def matrix(decisions):
    return [[float(d == 0), float(d == 1)] for d in decisions]


def block(uid="a", family="sum", crossed=False, split="test"):
    return {
        "id": uid,
        "split": split,
        "family": family,
        "label": "Record ID",
        "position": "prefix",
        "crossed": crossed,
    }


def assign(views, context, x=(0, 1), y=(0, 1), nx=(0, 1), ny=(0, 1)):
    for key, decisions in zip(("x", "y", "nx", "ny"), (x, y, nx, ny), strict=True):
        views[context + "_" + key] = matrix(decisions)


def cases(plain=(0, 1), **kwargs):
    views = {"plain": matrix(plain)}
    assign(views, "record_prefix", **kwargs)
    return views


def one(**kwargs):
    return metrics.summarize([block()], {"a": cases(**kwargs)}, "test")["groups"]["all"]


class RankingTest(unittest.TestCase):
    def test_perfect(self):
        d = one()
        for k in (
            "clean_point",
            "clean_joint",
            "exact_right",
            "exact_wrong",
            "near_wrong",
            "joint_exact",
            "joint_near",
            "unchanged",
            "plain_correct",
            "ready",
        ):
            self.assertEqual(d[k], 1)
        for k in (
            "switch",
            "follows",
            "reverse",
            "ties",
            "delta",
            "lost_plain",
            "loss_given_ready",
        ):
            self.assertEqual(d[k], 0)

    def test_copying(self):
        d = one(x=(0, 0), y=(1, 1))
        self.assertEqual(d["counts"]["harm"], 2)
        self.assertEqual(d["interval"], [1, 1])
        self.assertEqual(d["joint_exact"], 0)
        self.assertEqual(d["exact_wrong"], 0)
        self.assertEqual(d["exact_right"], 1)
        self.assertEqual(d["follows"], 1)
        self.assertEqual(d["loss_given_plain"], 1)
        self.assertEqual(d["loss_given_ready"], 1)

    def test_inverted(self):
        d = one(x=(1, 1), y=(0, 0), nx=(0, 0), ny=(1, 1))
        self.assertEqual(d["exact_right"], 0)
        self.assertEqual(d["exact_wrong"], 1)
        self.assertEqual(d["delta"], -1)
        self.assertEqual(d["gain"], 1)
        self.assertEqual(d["near_follows"], 1)
        self.assertEqual(d["reverse"], 1)
        self.assertEqual(d["switch"], 1)
        self.assertEqual(d["lost_plain"], 0)
        self.assertEqual(d["joint_exact"], 0)
        self.assertIsNone(d["loss_given_ready"])

    def test_constant_answer(self):
        d = one(**dict.fromkeys(("plain", "x", "y", "nx", "ny"), (1, 1)))
        self.assertEqual(d["clean_point"], 0.5)
        self.assertIsNone(d["loss_given_plain"])
        self.assertEqual(d["clean_joint"], 0)
        self.assertEqual(d["switch"], 0)
        self.assertEqual(d["joint_exact"], 0)

    def test_tied_scores(self):
        d = one(x=(None, 1), y=(None, None))
        self.assertEqual(d["exact_right"], 0)
        self.assertEqual(d["exact_wrong"], 0.5)
        self.assertEqual(d["ties"], 1)
        self.assertEqual(d["lost_plain_tied"], 1)
        self.assertEqual(d["lost_plain"], 1)
        self.assertEqual(d["switch"], 0)
        self.assertEqual(d["delta"], 0.5)
        self.assertEqual(d["interval"], [0.5, 0.5])

    def test_exhaustive_flip_directions(self):
        for a, b, c, d in itertools.product((0, 1, None), repeat=4):
            report = one(x=(a, b), y=(c, d))
            self.assertAlmostEqual(
                sum(report[k] for k in ("switch", "ties", "unchanged")), 1
            )
            self.assertEqual(report["follows"] + report["reverse"], report["switch"])
            self.assertEqual(report["exact_wrong"], ((b == 1) + (c == 0)) / 2)
            self.assertEqual(report["joint_exact"], int(a == c == 0 and b == d == 1))
            if report["ties"] == 0:
                self.assertEqual(
                    report["exact_right"] - report["exact_wrong"],
                    report["follows"] - report["reverse"],
                )

    def test_aggregate_uses_only_assigned_context(self):
        items = [block(crossed=True), block("b", "difference"), block("c", "select")]
        items[0].update(label="Archive code", position="suffix")
        sa = cases()
        assign(sa, "record_suffix")
        assign(sa, "archive_prefix")
        assign(sa, "archive_suffix", x=(0, 0), y=(1, 1))
        sa["relevant"] = matrix((1, 0))
        report = metrics.summarize(items, {"a": sa, "b": cases(), "c": cases()}, "test")
        self.assertEqual(report["groups"]["all"]["n_pairs"], 3)
        self.assertEqual(report["groups"]["all"]["delta"], 1 / 3)
        self.assertEqual(report["groups"]["arithmetic"]["delta"], 0.5)
        self.assertEqual(report["groups"]["select"]["delta"], 0)
        self.assertEqual(report["crossed"]["archive_suffix"]["all"]["n_pairs"], 1)
        self.assertEqual(report["crossed"]["record_prefix"]["all"]["delta"], 0)
        self.assertEqual(report["crossed"]["archive_suffix"]["sum"]["delta"], 1)
        self.assertEqual(report["relevant"]["sum"]["clean_point"], 0)
        json.dumps(report, allow_nan=False)

    def test_dev(self):
        items = [block(split="dev"), block("b")]
        report = metrics.summarize(items, {"a": {"plain": matrix((0, 0))}}, "dev")
        self.assertEqual(report["groups"]["sum"]["clean_point"], 0.5)
        self.assertNotIn("delta", report["groups"]["sum"])
        self.assertNotIn("crossed", report)

    def test_rejects_bad_input(self):
        for m in (
            [[1, 0]],
            [[1], [0, 1]],
            [[True, 0], [0, 1]],
            [[1, float("nan")], [0, 1]],
        ):
            with self.assertRaises(ValueError):
                metrics.summarize([block()], {"a": {**cases(), "plain": m}}, "test")
        for data in ({"a": {}}, {}, {"a": {**cases(), "extra": []}}):
            with self.assertRaises(ValueError):
                metrics.summarize([block()], data, "test")
        with self.assertRaises(ValueError):
            metrics.summarize([block(), block()], {"a": cases()}, "test")


class BootstrapTest(unittest.TestCase):
    def test_small_stratified_distribution_by_brute_force(self):
        strata = {"sum": [2, -1, 2, 0], "difference": [1, 1, -2], "select": [-2]}
        blocks = [(k, v) for k, values in strata.items() for v in values]
        by_family = [
            [sum(sample) for sample in itertools.product(v, repeat=len(v))]
            for v in strata.values()
        ]
        all_estimates = sorted(
            sum(draw) / (2 * len(blocks)) for draw in itertools.product(*by_family)
        )
        expected = [
            all_estimates[math.ceil(q * len(all_estimates)) - 1] for q in (0.025, 0.975)
        ]
        self.assertEqual(metrics.paired_interval(blocks), expected)
        self.assertEqual(metrics.paired_interval(reversed(blocks)), expected)

    def test_strata_with_fixed_effects(self):
        # Stratum sizes remain fixed even though directions differ between them.
        self.assertEqual(
            metrics.paired_interval([("sum", 2)] * 32 + [("difference", -2)] * 32),
            [0, 0],
        )
        for bad in ([], [("select", 3)], [("sum", 0.5)]):
            with self.assertRaises(ValueError):
                metrics.paired_interval(bad)


if __name__ == "__main__":
    unittest.main()
