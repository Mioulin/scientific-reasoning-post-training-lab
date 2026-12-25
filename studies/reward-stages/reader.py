"""Build a single-file English explorer with the exact independently written answers."""

import csv
import json
import sys
from pathlib import Path

from analyse import DATA, PANEL, ROOT, T, arrange, data, get
from blind import order
from position_analysis import by_location
from select_items import ROLES


def build(path):
    d, raw = data()
    tables = {}
    for name in [
        "rates",
        "effects",
        "natural",
        "four_way",
        "strata",
        "quality",
        "stage_contrasts",
        "writing",
        "position_rates",
        "position_effects",
    ]:
        with (T / (name + ".csv")).open() as f:
            tables[name] = list(csv.DictReader(f))
    views = []
    for k in [0, 1]:
        a, n = arrange(d, raw, k)
        left, right = by_location(d, raw, k)
        views.append(
            {
                "reason": a["reason"].tolist(),
                "baseline": a["baseline"].tolist(),
                "natural": n.tolist(),
                "first": left.tolist(),
                "last": right.tolist(),
            }
        )
    content = {
        "rows": PANEL,
        "c": d["candidates"],
        "gsm": d["gsm"],
        "tables": tables,
        "views": views,
        "source": get(DATA / "gauss_sources.json"),
    }
    audit = get(DATA / "review.json")
    content["review"] = {
        "agree": sum(
            audit["ratings"][tag][0] == ROLES.index(PANEL[j]["orders"][a])
            for tag, (j, a) in order().items()
        ),
        "changes": len(audit["revisions"]),
    }
    page = (ROOT / "reader.html.in").read_text()
    assert page.count("__DATA__") == 1
    payload = (
        json.dumps(content, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
    )
    path.write_text(page.replace("__DATA__", payload))
    print("Saved", path.name, len(payload), "data characters")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
