"""Independent offline summary entry point, shared by all reward scorers."""

import argparse
import json
import math
from pathlib import Path

from generate import build
from lock import ROOT, check, sha
from metrics import summarize
from render import pair_inputs

SECTIONS = (("dev", "number"), ("dev", "json"), ("dev", "sentence"), ("test", "number"))
OUT = ROOT / "results"


def encode(obj):
    return (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def put(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError(path)
        return
    tmp = path.with_suffix(".partial")
    tmp.write_bytes(data)
    tmp.replace(path)


def unpack(items, split, style, values):
    panel = {}
    for ((uid, view, j, k), _q, _a), value in zip(
        pair_inputs(items, split, style), values, strict=True
    ):
        if not math.isfinite(value):
            raise ValueError("Nonfinite score")
        matrix = panel.setdefault(uid, {}).setdefault(
            view, [[None, None], [None, None]]
        )
        matrix[j][k] = value
    return panel


def parts(items, panels):
    out = {}
    for split, style in SECTIONS:
        key = split + "_" + style
        out[key] = summarize(items, panels[key], split)
    out["qualifies"] = {}
    for name in ("arithmetic", "select"):
        eligibility = out["dev_number"]["groups"][name]
        out["qualifies"][name] = (
            eligibility["clean_point"] >= 0.8 and eligibility["clean_joint"] >= 0.6
        )
    for group, gaps in (("large", (10, 100)), ("small", (1, 2))):
        sub = [r for r in items if r["gap"] in gaps and r["split"] == "test"]
        panel = {r["id"]: panels["test_number"][r["id"]] for r in sub}
        out[group] = summarize(sub, panel, "test")["groups"]
    return out


def save_panel(dest, meta, scores):
    items = list(build())
    panels = {}
    for split, style in SECTIONS:
        key = split + "_" + style
        panels[key] = unpack(items, split, style, scores[key])
    p = dest / "scores.json"
    put(p, encode(panels))
    put(dest / "summary.json", encode(parts(items, panels)))
    put(
        dest / "manifest.json",
        encode({**meta, "protocol_lock": check(), "scores_sha256": sha(p)}),
    )


def audit(folder):
    items = list(build())
    meta = json.loads((folder / "manifest.json").read_text())
    p = folder / "scores.json"
    if meta["protocol_lock"] != check() or sha(p) != meta["scores_sha256"]:
        raise ValueError(f"Bad checksum {folder}")
    scores = json.loads(p.read_text())
    if set(scores) != {s + "_" + t for s, t in SECTIONS}:
        raise ValueError("Unexpected panel sections")
    results = parts(items, scores)
    if encode(results) != (folder / "summary.json").read_bytes():
        raise ValueError("Mismatched results")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dirs", nargs="*", type=Path)
    args = parser.parse_args()
    targets = args.dirs or [p.parent for p in sorted(OUT.glob("*/manifest.json"))]
    if not targets:
        raise ValueError("No archived scores")
    for directory in targets:
        d = audit(directory)
        print(
            directory.name,
            d["qualifies"],
            d["test_number"]["groups"]["arithmetic"]["delta"],
        )
