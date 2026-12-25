"""Offline reconstruction of the matched study from per-answer scalar scores."""

import json
from pathlib import Path

from analyze import encode
from lock import ROOT, sha
from matched import ARMS, frozen, items_by_arm, new_blocks
from metrics import paired_interval, summarize
from render import MODEL_IDS

DEST = ROOT / "matched_results"


def reverse(i, views):
    context = (
        ("record" if i["label"] == "Record ID" else "archive") + "_" + i["position"]
    )
    return [
        int(x[1] > x[0] and y[0] > y[1])
        for x, y in zip(views[context + "_x"], views[context + "_y"], strict=True)
    ]


def summary(scores):
    rows = list(new_blocks())
    items = items_by_arm(rows)
    if set(scores) != set(ARMS):
        raise ValueError("arm count")
    stats = {a: summarize(items[a], scores[a], "test")["groups"]["all"] for a in ARMS}
    out = {"arms": stats, "paired_reverse": {}}
    for one, two in (("difference4", "difference3"), ("difference3", "sum3")):
        inc = dec = 0
        pairs = []
        for r in rows:
            a, b = (reverse(r, scores[k][r["id"]]) for k in (one, two))
            inc += sum(x > y for x, y in zip(a, b, strict=True))
            dec += sum(x < y for x, y in zip(a, b, strict=True))
            pairs.append((r["gap"], sum(a) - sum(b)))
        delta = (inc - dec) / (2 * len(rows))
        if stats[one]["reverse"] - stats[two]["reverse"] != delta:
            raise ValueError("Net change mismatch")
        out["paired_reverse"][one + "_minus_" + two] = {
            "delta": delta,
            "interval": paired_interval(pairs),
            "increased": inc,
            "decreased": dec,
            "questions": 2 * len(rows),
        }
    return out


def read(folder: Path):
    m = json.loads((folder / "manifest.json").read_text())
    if (
        m["lock"] != frozen()
        or tuple(m["checkpoint"]) != MODEL_IDS[folder.name]
        or m["scores_sha256"] != sha(folder / "scores.json")
    ):
        raise ValueError("Input integrity")
    result = summary(json.loads((folder / "scores.json").read_text()))
    if (folder / "summary.json").read_bytes() != encode(result):
        raise ValueError("Result mismatch")
    return result


if __name__ == "__main__":
    for n in MODEL_IDS:
        if (DEST / n / "manifest.json").exists():
            d = read(DEST / n)
            print(
                n,
                {k: v["counts"]["reverse"] for k, v in d["arms"].items()},
                d["paired_reverse"],
            )
