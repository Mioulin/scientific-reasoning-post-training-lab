"""Build the self-contained British English reader from audited results."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from design import DRAWS, ROOT
from statistics_e3 import RESULTS, TABLE, TEST, load


def value(s):
    try:
        return float(s)
    except ValueError:
        return s


def read(name):
    with (TABLE / (name + ".csv")).open() as f:
        return [{k: value(v) for k, v in row.items()} for row in csv.DictReader(f)]


def build(path):
    curves = defaultdict(lambda: [0, 0, 0.0, 0])
    for r in read("curves"):
        t = curves[r["learner"], int(r["half"]), r["arm"], int(r["step"])]
        t[0] += r["train_correct"] / r["train_n"] / 9
        t[1] += r["dev_correct"] / 32 / 9
        t[2] += r["train_loss"] / 9
        t[3] += 1
    if any(t[-1] != 9 for t in curves.values()):
        raise ValueError("Missing paired fit")
    panels = {}
    for name in ("sky", "tulu", "sky_llama"):
        file = RESULTS / "interventions" / (name + ".json")
        if file.exists():
            info = load(file)
            panels[name] = {
                "original": info[str(DRAWS[0])]["original"][:48],
                **{str(d): info[str(d)]["projected"][:48] for d in DRAWS},
            }
    paths = defaultdict(lambda: [0.0, 0.0, 0.0, 0])
    for r in read("training_paths"):
        z = paths[r["learner"], r["arm"], int(r["step"])]
        z[0] += r["reverse"] / 9
        z[1] += r["near_reverse"] / 9
        z[2] += r["clean"] / 9
        z[3] += 1
    if len(paths) != 480 or any(z[3] != 9 for z in paths.values()):
        raise ValueError("Trajectory count")
    bundle = {
        "paths": [list(k) + v[:3] for k, v in paths.items()],
        "items": TEST,
        "panels": panels,
        "rows": read("group_means"),
        "curves": [list(k) + v[:3] for k, v in curves.items()],
        "effects": [
            r
            for r in read("paired_effects")
            if r["metric"] == "reverse" and r["treatment"] == "operand"
        ],
        "heads": read("readout_interventions"),
        "refs": read("references"),
    }
    content = json.dumps(
        bundle, separators=(",", ":"), allow_nan=False, ensure_ascii=False
    ).replace("<", "\\u003c")
    path.write_text((ROOT / "study.html.in").read_text().replace("@@BUNDLE@@", content))
    print(
        path.name,
        len(panels),
        "model interventions",
        len(bundle["rows"]),
        "training conditions including half-data runs",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    build(p.parse_args().path)
