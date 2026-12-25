"""Build a standalone results explorer from the audited panel tables and raw scores."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from analyse import ARMS, TABLES, raw
from design import DATA, MODELS, ROOT, VIEWS, get


def number(x):
    try:
        return float(x)
    except ValueError:
        return x


def table(name):
    with (TABLES / (name + ".csv")).open() as f:
        return [{k: number(v) for k, v in r.items()} for r in csv.DictReader(f)]


def build(out):
    pack = {k: table(k) for k in ["summary", "primary", "best", "four", "numerics"]}
    pack["pooled"] = [
        r
        for r in table("pooled")
        if r["group"] in ["full", "calculation", "no_stem_match", "strict_controls"]
    ]
    pack["transitions"] = [
        r
        for r in table("transitions")
        if r["subset"] == "full" and r["before"] == "away" and r["after"] == "follow"
    ]
    pack["arms"] = ARMS
    pack["models"] = MODELS
    pack["views"] = VIEWS
    pack["items"] = get(DATA / "items.json")
    pack["data"] = {}
    inputs = get(DATA / "indices.json")
    ix = np.asarray([[p["views"][k] for k in VIEWS] for p in inputs["panels"]])
    for model in MODELS:
        s, runs, _ = raw(model)
        pack["data"][model] = {}
        for arm in ARMS:
            sel = [i for i, r in enumerate(runs) if r[0] == arm]
            x = s[sel][:, ix]
            m = x[..., 0] - x[..., 1]
            pack["data"][model][arm] = [
                {
                    "tag": "Deck {} · seed {}".format(*tuple(runs[j][1:]))
                    if runs[j][1]
                    else "Original readout",
                    "m": m[t].tolist(),
                }
                for t, j in enumerate(sel)
            ]
    t = (ROOT / "reader.html.in").read_text()
    assert t.count("__DATA__") == 1
    out.write_text(
        t.replace(
            "__DATA__",
            json.dumps(pack, allow_nan=False, separators=(",", ":")).replace(
                "</", "<\\/"
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    build(p.parse_args().output)
