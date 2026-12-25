"""Build an offline, source-linked reader from the experiment archives."""

import csv
import json
import sys
from pathlib import Path

from analyse import GROUPS, ROOT, ROWS, TX, scores
from robustness import fp32


def build(path):
    data = {"rows": ROWS, "models": {}, "tables": {}}
    for name in GROUPS:
        a, b, _ = scores(name)
        data["models"][name] = {
            "main": a.tolist(),
            "native": b.tolist(),
            "precise": {}
            if name.endswith("_letter")
            else {str(i): s.tolist() for i, s in fp32(name).items()},
        }
    for key in ["summary", "primary", "joint", "checks", "precision"]:
        with (TX / (key + ".csv")).open() as f:
            data["tables"][key] = list(csv.DictReader(f))
    data["gauss"] = json.loads((ROOT / "data/gauss_sources.json").read_text())
    base = (ROOT / "reader.html.in").read_text()
    assert base.count("__RESULTS__") == 1
    path.write_text(
        base.replace(
            "__RESULTS__",
            json.dumps(
                data, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            ).replace("</", "<\\/"),
        )
    )


if __name__ == "__main__":
    build(Path(sys.argv[1]))
