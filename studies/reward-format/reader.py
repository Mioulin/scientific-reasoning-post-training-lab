"""Self-contained reader. Only source links use the internet."""

import csv
import json
import sys
from pathlib import Path

from analyse import KEYS, ROWS, T, load
from challenge_analysis import read_challenge
from design import DATA, FORMATS, MODELS, ROOT, answers, get
from precision_analysis import read as high_precision


def build(path):
    data = {"rows": ROWS, "models": {}, "tables": {}}
    for m in MODELS:
        data["models"][m] = {f: [s.tolist() for s in load(m, f)[:2]] for f in FORMATS}
    for m in MODELS:
        for f, panels in high_precision(m).items():
            data["models"][m][f].append(
                {str(i): x.tolist() for i, x in zip(KEYS, panels, strict=True)}
            )
    for key in [
        "summary",
        "comparisons",
        "quality",
        "directions",
        "positions",
        "rotation",
        "rotation_cases",
        "challenge",
        "families",
        "tokens",
    ]:
        with (T / (key + ".csv")).open() as stream:
            data["tables"][key] = list(csv.DictReader(stream))
    data["gauss"] = get(DATA / "gauss_sources.json")
    sols = get(DATA / "solutions.json")
    data["texts"] = [{f: answers(r, f, sols) for f in FORMATS} for r in ROWS]
    data["errors"] = get(DATA / "mistakes.json")
    data["challenge"] = get(DATA / "challenge.json")["items"]
    data["paired"] = {m: read_challenge(m).tolist() for m in MODELS}
    template = (ROOT / "reader.html.in").read_text()
    assert template.count("__RESULTS__") == 1
    payload = (
        json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
    )
    path.write_text(template.replace("__RESULTS__", payload))
    print(
        "Saved",
        path.name,
        "with",
        len(ROWS),
        "questions and",
        len(data["models"]),
        "models.",
    )


if __name__ == "__main__":
    build(Path(sys.argv[1]))
