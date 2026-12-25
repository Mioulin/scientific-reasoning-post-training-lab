"""Model-independent preference menus and resource manifests."""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from .data import response
from .pairs import ROOT, read_items

CONFIG = Path("configs/pairs.json")
RUN = ROOT / "runs"
CONDITIONS = ("compact", "paraphrase", "indent", "one_sided")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(data)
    tmp.replace(path)


def settings():
    cfg = json.loads(CONFIG.read_text())
    if sha(ROOT / "items.jsonl") != cfg["items_sha256"]:
        raise ValueError("Unrecognised dataset")
    items = read_items()
    return cfg, items


def sign_map(items):
    counts = Counter()
    signs = {}
    rates = sorted(
        (r for r in items if r["family"] == "rate" and r["split"] == "train"), key=lambda r: r["block"]
    )
    for row in rates:
        x, y = row["values"]
        p, q = [re.findall("[0-9]+", s) for s in row["questions"]]
        key = (y - x, p[0] == q[0])
        signs[row["block"]] = 1 if counts[key] % 2 == 0 else -1
        counts[key] += 1
    if len(counts) != 8 or set(counts.values()) != {6}:
        raise ValueError("Unbalanced training strata")
    return signs


def preferences(rows, arm):
    """Return prompt / chosen / rejected strings. No order info is passed to the model."""
    signs = sign_map(rows)
    for row in rows:
        if row["split"] != "train":
            continue
        x, y = row["values"]
        other = {
            "one_sided": [y, row["foil"]],
            "mirrored": [y, x],
            "block_balanced": [y, row["foil"]] if signs[row["block"]] == 1 else [2 * x - y, x],
        }[arm]
        for q, good, bad in zip(row["questions"], (x, y), other, strict=True):
            yield q, response(good), response(bad)


def menu(row, condition):
    """Two questions, two independently scored strings each, gold indices in this menu."""
    if condition not in CONDITIONS:
        raise ValueError(condition)
    x, y = row["values"]
    prompts = row["paraphrases" if condition == "paraphrase" else "questions"]
    answers = [[x, y], [y, row["foil"]] if condition == "one_sided" else [x, y]]
    gold = [0, 0 if condition == "one_sided" else 1]

    def render(v):
        s = response(v)
        return json.dumps(json.loads(s), indent=2) if condition == "indent" else s

    return [(q, render(a), render(b), g) for q, (a, b), g in zip(prompts, answers, gold, strict=True)]
