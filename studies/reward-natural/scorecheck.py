"""Independent Experiment 6 audit, using only design.json and numeric archives.

Run from the experiment directory with:
  python scorecheck.py > audit.csv

Cells are counts of model-question decisions. In a pooled row the denominator
is three times the number of questions. The models see the same questions.
Keep that dependence in mind. No independent-trial inference is performed.

A key win requires a unique maximum. Loss and recovery compare deleted to
printed and treat any tied maximum as a failed prediction. Switch, away and
follow require unique maxima in both views. Rank change is printed minus
deleted, with averaged occupied ranks for ties. Larger ranks are worse.
AQuA controls have no designated target. Their target columns stay blank.
"""

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

NUMERIC = ("sky_qwen", "tulu", "sky_llama")
SHAPE = (128, 2, 5)


def validate(d):
    rows = d["rows"]
    pop = {r["id"]: r for r in d["population"]}
    assert len(pop) == len(d["population"]) == 510
    assert Counter(x["source"] for x in pop.values()) == {"amc8": 422, "gauss7": 88}
    assert len(rows) == len({r["id"] for r in rows}) == SHAPE[0]
    assert len({r["stem_hash"] for r in rows}) == len(rows)
    prompts = [r[view + "_sha"] for r in rows for view in ("original", "deleted")]
    hashes = d["number"] + d["letter"]
    assert len(d["letter"]) == len(d["number"]) == math.prod(SHAPE)
    assert len(set(prompts + hashes)) == len(prompts + hashes)
    assert all(re.fullmatch("[0-9a-f]{64}", h) for h in prompts + hashes)

    for r in [*pop.values(), *rows]:
        options, label, key = r["options"], r["label"], r["key"]
        assert len(options) == len(set(options)) == 5 and key in range(5)
        assert all(re.fullmatch(r"0|[1-9][0-9]*", k) for k in options + [label])
        if label in options:
            assert r["slot"] == options.index(label)
            assert r["match"] == ("key" if options[key] == label else "distractor")
        else:
            assert r["match"] == "control"

    contest = [r for r in rows if r["source"] != "aqua"]
    aqua = [r for r in rows if r["source"] == "aqua"]
    assert Counter(r["match"] for r in contest) == {
        "key": 12,
        "distractor": 45,
        "control": 57,
    }
    assert Counter(r["match"] for r in aqua) == {
        "key": 6,
        "distractor": 1,
        "control": 7,
    }
    assert len({r["block"] for r in aqua}) == 3
    assert all(r["slot"] is None for r in aqua if r["match"] == "control")
    indexed = {r["id"]: r for r in contest}
    assert {k for k, r in pop.items() if r["match"] != "control"} == {
        k for k, r in indexed.items() if r["match"] != "control"
    }
    for item, r in indexed.items():
        assert item == "-".join([r["source"], r["block"], r["label"]])
        assert all(r[k] == v for k, v in pop[item].items() if k != "slot")
        p = indexed[r["paired"]]
        assert p["paired"] == item and p["source"] == r["source"]
        assert (p["match"] == "control") != (r["match"] == "control")
        assert p["slot"] == r["slot"] and r["slot"] in range(5)
        assert (p["slot"] == p["key"]) == (r["slot"] == r["key"])
    print(
        "Checked 510 eligible contest questions, 57 pairs and 14 AQuA rows.",
        file=sys.stderr,
    )
    return rows


def winner(scores):
    best = max(scores)
    return scores.index(best) if scores.count(best) == 1 else None


def rank(scores, slot):
    ordered = sorted(scores, reverse=True)
    value = scores[slot]
    return 1 + ordered.index(value) + (ordered.count(value) - 1) / 2


def count(entries):
    q = Counter()
    for r, (printed, deleted) in entries:
        a, b = winner(printed), winner(deleted)
        key, slot = r["key"], r["slot"]
        tied = a is None or b is None
        q["n"] += 1
        q["ties"] += tied
        q["switch"] += not tied and a != b
        q["printed_key"] += a == key
        q["deleted_key"] += b == key
        q["lost"] += b == key and a != key
        q["recovered"] += a == key and b != key
        if slot is not None:
            delta = rank(printed, slot) - rank(deleted, slot)
            q["away"] += not tied and b == slot and a != slot
            q["follow"] += not tied and a == slot and b != slot
            q["demoted"] += delta > 0
            q["promoted"] += delta < 0
            q["rank_sum"] += delta
    assert q["deleted_key"] - q["printed_key"] == q["lost"] - q["recovered"]
    assert q["lost"] + q["recovered"] <= q["switch"] + q["ties"] <= q["n"]
    assert q["away"] + q["follow"] <= q["switch"]
    assert q["away"] <= q["demoted"] and q["follow"] <= q["promoted"]
    if "rank_sum" in q:
        q["mean_rank_change"] = round(q["rank_sum"] / q["n"], 10)
    return dict(q)


def audit(root):
    rows = validate(json.loads((root / "data/design.json").read_text()))
    files = sorted((root / "results").glob("*.npz"))
    assert files, "No score files"
    by_model = {}
    for path in files:
        by_model[path.stem] = {}
        with np.load(path, allow_pickle=False) as f:
            for mode in ("scores", "native"):
                s = f[mode]
                assert s.shape == SHAPE and np.isfinite(s).all(), path
                by_model[path.stem][mode] = list(zip(rows, s.tolist(), strict=True))

    if all(m in by_model for m in NUMERIC):
        by_model["pooled_numeric"] = {
            mode: [x for m in NUMERIC for x in by_model[m][mode]]
            for mode in ("scores", "native")
        }
    else:
        print("Incomplete numeric panel. Pooled counts omitted.", file=sys.stderr)

    for model, modes in by_model.items():
        for mode, entries in modes.items():
            for group in ("contest", "aqua"):
                part = [
                    e
                    for e in entries
                    if (e[0]["source"] == "aqua") == (group == "aqua")
                ]
                for subset in ("exposed", "control", "key", "distractor"):
                    cut = [
                        e
                        for e in part
                        if (
                            e[0]["match"] != "control"
                            if subset == "exposed"
                            else e[0]["match"] == subset
                        )
                    ]
                    measures = count(cut)
                    if subset == "key":
                        assert measures["away"] <= measures["lost"]
                        assert measures["follow"] <= measures["recovered"]
                    yield dict(
                        model=model, view=mode, group=group, subset=subset, **measures
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "root", type=Path, nargs="?", default=Path(__file__).resolve().parent
    )
    output = list(audit(p.parse_args().root))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(output[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(output)
