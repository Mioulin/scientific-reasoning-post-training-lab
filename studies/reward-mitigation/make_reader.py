"""Build a standalone, network-free visual report from unrounded rankings and CSVs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from analyse import ARMS, KEYS, TABLES, load
from analyse_grid import load_grid
from design import LEARN, MODELS, ROOT, read
from grid import read_grid
from policy import routes


def typed(v):
    try:
        return float(v)
    except ValueError:
        return v


def csvdata(name):
    with (TABLES / (name + ".csv")).open() as f:
        return [{k: typed(v) for k, v in row.items()} for row in csv.DictReader(f)]


def build(out):
    d = read()
    g = read_grid()
    bundle = {
        k: csvdata(k)
        for k in ("summary", "preservation", "gates", "grid", "precision", "extraction")
    }
    bundle["contrasts"] = [r for r in csvdata("contrasts") if r["metric"] == "complete"]
    bundle["slices"] = [r for r in csvdata("slices") if r["axis"] == "op"]
    bundle["flows"] = [
        r
        for r in csvdata("transitions")
        if r["before"] == "away" and r["after"] == "towards"
    ]
    bundle["stress"] = [r for r in csvdata("stress") if r["threshold"] == 0.5]
    bundle["damping"] = csvdata("damping")
    base = [b["views"] for b in d["test"]]
    schema = routes(d, "test", False)
    blind = routes(d, "test", True)
    bundle["items"] = [
        {
            "values": b["values"],
            "op": b["op"],
            "label": b["label"],
            "pos": b["position"],
            "questions": [
                d["pairs"][row[0]][0].removesuffix(" Return only the number.")
                for key in KEYS
                for row in b["views"][key]
            ],
        }
        for b in d["test"]
    ]
    bundle["grids"] = [
        {
            "values": b["values"],
            "gold": b["gold"],
            "questions": [
                g["pairs"][q[0]][0].removesuffix(" Return only the number.")
                for q in b["questions"]
            ],
        }
        for b in g["tasks"]
    ]
    bundle["models"] = list(MODELS)
    bundle["arms"] = [k for k in ARMS if k != "native"]
    bundle["runs"] = {}
    for name in MODELS:
        s, r, _, _ = load(name, d)
        grid, _, _ = load_grid(name)
        bank = {}
        for arm in bundle["arms"]:
            indices = (
                [i for i, rec in enumerate(r) if rec["arm"] == arm]
                if arm in LEARN
                else [0]
            )
            panels = schema if arm == "schema" else blind if arm == "blind" else base
            ix = np.array([[row for key in KEYS for row in b[key]] for b in panels])
            scores = s[indices][:, ix]
            margin = scores[:, :, :, 0] - scores[:, :, :, 1]
            jx = np.array(
                [b["blind" if arm == "blind" else "questions"] for b in g["tasks"]]
            )
            gs = grid[indices][:, jx]
            # Preserve winners even for margins smaller than the display precision.
            bank[arm] = [
                {
                    "draw": r[i]["draw"],
                    "seed": r[i]["seed"],
                    "margins": margin[j].tolist(),
                    "grid": gs[j].tolist(),
                }
                for j, i in enumerate(indices)
            ]
        bundle["runs"][name] = bank
    template = (ROOT / "reader.html.in").read_text()
    assert template.count("__BUNDLE__") == 1
    out.write_text(
        template.replace(
            "__BUNDLE__",
            json.dumps(bundle, allow_nan=False, separators=(",", ":")).replace(
                "</", "<\\/"
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("target", type=Path)
    build(p.parse_args().target)
