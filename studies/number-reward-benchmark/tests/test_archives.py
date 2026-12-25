"""Independent per-answer verification on any delivered supplemental panels."""

import json
import math
import unittest
from collections import defaultdict
from pathlib import Path

from independent_check import digest, interval, recount

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads(path.read_text())


def as_signs(pairs):
    return [int(a > b) - int(a < b) for a, b in (pairs[0], pairs[1][::-1])]


class ArchiveTests(unittest.TestCase):
    def test_recount(self):
        items = [
            json.loads(s)
            for s in (ROOT / "data/matched.jsonl").read_text().splitlines()
        ]
        for folder in ("matched_results", "sentence_results"):
            for log in (ROOT / folder).glob("*/manifest.json"):
                parent = log.parent
                m = load(log)
                self.assertEqual(digest(parent / "scores.json"), m["scores_sha256"])
                scores = load(parent / "scores.json")
                report = load(parent / "summary.json")
                reverse = {}
                for arm, views in scores.items():
                    rows = [{**i, "family": arm} for i in items]
                    signs = {
                        k: {v: as_signs(p) for v, p in panel.items()}
                        for k, panel in views.items()
                    }
                    self.assertEqual(len(signs), 32)
                    c = recount(rows, signs, "", report["arms"][arm])
                    self.assertEqual(c["unchanged"] + c["switch"] + c["ties"], 64)
                    reverse[arm] = []
                    for i in rows:
                        p = signs[i["id"]]
                        v = i["label"].split()[0].lower() + "_" + i["position"]
                        reverse[arm].append(
                            [
                                int(p[v + "_x"][0] < 0 < p[v + "_y"][0]),
                                int(p[v + "_y"][1] < 0 < p[v + "_x"][1]),
                            ]
                        )
                for change, result in report["paired_reverse"].items():
                    a, b = change.split("_minus_")
                    strata = defaultdict(list)
                    deltas = []
                    for item, x, y in zip(items, reverse[a], reverse[b], strict=True):
                        strata[item["gap"]].append(sum(x) - sum(y))
                        deltas.extend(l - r for l, r in zip(x, y, strict=True))
                    self.assertEqual(interval(strata), result["interval"])
                    self.assertEqual(deltas.count(1), result["increased"])
                    self.assertEqual(deltas.count(-1), result["decreased"])
                    self.assertEqual(sum(deltas) / 64, result["delta"])

    def test_streaming_metadata(self):
        for folder in ("matched_results", "sentence_results"):
            for log in (ROOT / folder).glob("*/manifest.json"):
                m = load(log)
                if m.get("execution") == "layerwise":
                    self.assertEqual(m["code_sha256"], digest(ROOT / "stream.py"))
                    for key in ("dev_number", "dev_sentence"):
                        v = m["native_validation"][key]
                        self.assertEqual(
                            (v["batched"], v["different"], v["max_abs"]), (192, 0, 0)
                        )
                        self.assertTrue(v["identical_single_and_batch_checks"])
                for s in m["sections"].values():
                    self.assertEqual(s["n"], 640)
                    self.assertEqual(len(s["checks"]), 4)
                    for c in s["checks"]:
                        a, b = c["batch"]
                        x, y = c["single"]
                        self.assertTrue(all(map(math.isfinite, [a, b, x, y])))
                        self.assertEqual(
                            c["same_sign"], (a > b) - (a < b) == (x > y) - (x < y)
                        )
