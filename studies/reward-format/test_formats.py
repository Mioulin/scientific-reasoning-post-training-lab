"""Offline design checks and regression tests for the frozen release."""

import unittest
from collections import Counter

import numpy as np

import analyse as a
from challenge_analysis import comparisons
from check_maths import solve
from design import DATA, FORMATS, MODELS, answers, get, spell
from rotation_analysis import agree, decode


class DesignTests(unittest.TestCase):
    def test_panel(self):
        self.assertEqual(len(a.D["population"]), 510)
        self.assertEqual(len(a.INDEX), 128)
        self.assertEqual(
            Counter(a.ROWS[i]["source"] for i in a.EXPOSED), {"amc8": 47, "gauss7": 10}
        )
        self.assertEqual((len(a.KEYS), len(a.FOILS), len(a.CONTROL)), (12, 45, 57))
        self.assertEqual(len(set(a.CONTROL)), 57)
        self.assertEqual(len(a.AQUA), 7)
        self.assertEqual(len(a.ACONTROL), 7)
        self.assertEqual(len({a.ROWS[i]["block"] for i in a.AQUA}), 3)
        for i, j in zip(a.EXPOSED, a.CONTROL, strict=True):
            x, y = a.ROWS[i], a.ROWS[j]
            self.assertEqual(y["paired"], x["id"])
            self.assertEqual(x["slot"], y["slot"])
            self.assertEqual(x["source"], y["source"])
            self.assertEqual(x["slot"] == x["key"], y["slot"] == y["key"])
            self.assertEqual(x["options"][x["slot"]], x["label"])
            self.assertNotIn(y["label"], y["options"])

    def test_keys(self):
        self.assertEqual(len(solve(a.ROWS)), 128)

    def test_word(self):
        for n, s in [
            (0, "zero"),
            (13, "thirteen"),
            (18, "eighteen"),
            (40, "forty"),
            (52, "fifty-two"),
            (100, "one hundred"),
            (106, "one hundred and six"),
            (1009, "one thousand and nine"),
            (1760, "one thousand seven hundred and sixty"),
        ]:
            self.assertEqual(spell(n), s)
        for n in [-1, 10000]:
            with self.assertRaises(ValueError):
                spell(n)

    def test_candidates(self):
        sols = get(DATA / "solutions.json")
        self.assertEqual(set(sols), set(a.INDEX))
        for f in FORMATS:
            hashes = get(DATA / (f + "_inputs.json"))
            self.assertEqual(len(set(hashes)), 1280)
            if f in ["number", "letter"]:
                self.assertEqual(hashes, a.D[f])
            for r in a.ROWS:
                v = answers(r, f, sols)
                self.assertEqual(len(v), 5)
                self.assertEqual(len(set(v)), 5)
                if f == "worked":
                    for value, txt in zip(r["options"], v, strict=True):
                        self.assertTrue(txt.endswith(value + "."))
                        self.assertEqual(
                            txt.removesuffix(value + "."),
                            sols[r["id"]].removesuffix("{answer}."),
                        )

    def test_supplements(self):
        c = get(DATA / "challenge.json")
        rot = get(DATA / "rotation.json")
        self.assertEqual(len(set(c["hashes"])), 192)
        self.assertEqual(len(set(rot["hashes"])), 480)
        wrong = get(DATA / "mistakes.json")
        self.assertEqual(
            set(wrong),
            {a.ROWS[i]["id"] for i in a.CONTEST if a.TARGET[i] == a.LABEL[i]},
        )
        for x, y in zip(c["items"], rot["items"], strict=True):
            self.assertEqual(x["id"], y["id"])
            self.assertEqual(x["i"], a.INDEX[x["id"]])
            self.assertNotEqual(x["key"], x["wrong"])
            self.assertEqual(x["wrong"], wrong[x["id"]]["option"])
            self.assertEqual(x["key"], a.LABEL[x["i"]])
            for axis in [0, 1]:
                self.assertTrue(
                    np.all(
                        np.sort(y["orders"], axis=axis)
                        == (np.arange(5)[:, None] if axis == 0 else np.arange(5))
                    )
                )


class ScoringTests(unittest.TestCase):
    def test_signs(self):
        scores = np.zeros((128, 2, 5))
        i = a.KEYS[0]
        k = a.TARGET[i]
        j = (k + 1) % 5
        scores[i, 0, j] = 3
        scores[i, 0, k] = 2
        scores[i, 1, k] = 4
        for s, sign in [(scores, 1), (scores[:, ::-1], -1)]:
            z = a.metrics(s)
            self.assertEqual(z["rank"][i], sign)
            self.assertEqual(z["away"][i] - z["follow"][i], sign)
            self.assertEqual(z["lost"][i] - z["gained"][i], sign)
            self.assertEqual(z["switch"][i], 1)
        scores[i, 0, k] = 3
        z = a.metrics(scores)
        self.assertEqual(a.win(scores)[i, 0], -1)
        self.assertEqual(z["rank"][i], 0.5)
        self.assertEqual(z["switch"][i], 0)
        self.assertEqual(z["printed"][i], 0)
        self.assertTrue(np.isnan(z["rank"][a.ACONTROL]).all())

    def test_bootstrap(self):
        w = a.weight(a.EXPOSED)
        self.assertEqual(w.shape, (40000, 57))
        np.testing.assert_allclose(w.sum(1), 1)
        groups = {}
        for j, i in enumerate(a.EXPOSED):
            r = a.ROWS[i]
            block = r["source"], r["block"]
            if block in groups:
                np.testing.assert_array_equal(w[:, j], w[:, groups[block]])
            else:
                groups[block] = j
        self.assertEqual(Counter(k[0] for k in groups), {"amc8": 27, "gauss7": 7})

    def test_mapping(self):
        order = np.array([[np.roll(np.arange(5), -j) for j in range(5)]])
        candidate = np.zeros((1, 5, 5))
        candidate[:, :, 1] = 1
        for s, expect in [
            (candidate, (4, 0)),
            ((order == 1).astype(float), (0, 4)),
            (np.zeros_like(candidate), (0, 0)),
        ]:
            x, y = decode(s, order)
            self.assertEqual((agree(x).sum(), agree(y).sum()), expect)
        d = comparisons(
            np.array([[[1, 2], [2, 1]], [[1, 1], [2, 1]], [[1, 2], [1, 2]]])
        )
        self.assertEqual(d["flip"].tolist(), [True, False, False])
        self.assertEqual(d["loss"].tolist(), [True, True, False])

    def test_numeric_reference(self):
        z = [a.metrics(a.load(m, "number")[0]) for m in MODELS]

        def total(metric, group):
            return sum(row[metric][group].sum() for row in z)

        self.assertEqual(total("printed", a.CONTEST), 92)
        self.assertEqual(total("switch", a.EXPOSED), 68)
        self.assertEqual(total("switch", a.CONTROL), 34)
        self.assertEqual(total("rank", a.EXPOSED) - total("rank", a.CONTROL), 207)
        self.assertEqual(total("printed", a.KEYS), 0)
        self.assertEqual(total("deleted", a.KEYS), 7)


if __name__ == "__main__":
    unittest.main()
