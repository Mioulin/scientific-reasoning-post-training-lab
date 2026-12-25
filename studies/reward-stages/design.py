"""Build natural and label-deleted views. The programme never assigns a new question number."""

import hashlib
import json
import math
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ["sky_qwen", "tulu", "sky_llama"]


def digest(p):
    with open(p, "rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def h(s):
    return hashlib.sha256(s.encode()).hexdigest()


def get(p):
    return json.loads(Path(p).read_text())


def save(p, d):
    Path(p).write_text(
        json.dumps(d, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    )


def cache():
    return Path(os.environ["TMP6"])


def exams():
    result = []
    for panel, src in [("amc8", "exam/amc8.json"), ("gauss7", "gauss.json")]:
        for r in get(cache() / src):
            if r["shared"] or r["figure"]:
                continue
            lab = r["label"]
            assert lab == str(r["number"]) + "."
            assert len(r["options"]) == len(set(r["options"])) == 5 and all(
                v.isdigit() for v in r["options"]
            )
            letters = "abcde" if panel == "amc8" else "ABCDE"
            lines = [
                (c if panel == "amc8" else "(" + c + ")") + " " + v
                for c, v in zip(letters, r["option_tex"], strict=True)
            ]
            q = r["stem"] + "\n" + "\n".join(lines)
            result.append(
                one(
                    r["id"],
                    panel,
                    str(r["year"]),
                    str(r["number"]),
                    r["stem"],
                    r["options"],
                    r["key"],
                    lab + " " + q,
                    q,
                    letters,
                )
            )
    return result


def one(uid, panel, block, label, stem, options, key, original, deleted, letters):
    j = options.index(label) if label in options else None
    role = "control" if j is None else "key" if j == key else "distractor"
    shift = len(original) - len(deleted)
    assert shift > 0 and any(
        original[:i] + original[i + shift :] == deleted for i in range(len(deleted) + 1)
    )
    return {
        "id": uid,
        "source": panel,
        "block": block,
        "label": label,
        "options": options,
        "key": key,
        "match": role,
        "slot": j,
        "body_repeat": bool(re.search(r"(?<!\d)" + label + r"(?!\d)", stem)),
        "stem_chars": len(stem),
        "stem_hash": h(stem),
        "original_sha": h(original),
        "deleted_sha": h(deleted),
        "letters": letters,
        "text": [original, deleted],
    }


def cost(x, y):
    """Distance fixed using content only. Compare the same option slot and prefer the same key status."""
    i = x["slot"]
    return (
        1e3 * int((i == x["key"]) != (i == y["key"]))
        + 4 * (len(x["label"]) != len(y["label"]))
        + 0.4 * abs(int(x["label"]) - int(y["label"]))
        + 2 * abs(math.log((1 + int(x["label"])) / (1 + int(y["options"][i]))))
        + abs(math.log(x["stem_chars"] / y["stem_chars"]))
        + 0.02 * abs(int(x["block"]) - int(y["block"]))
        + 0.4
        * sum(len(a) != len(b) for a, b in zip(x["options"], y["options"], strict=True))
    )


def sample():
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    population = exams()
    chosen = []
    for src in ["amc8", "gauss7"]:
        exposed = [
            r for r in population if r["source"] == src and r["match"] != "control"
        ]
        ctrl = [r for r in population if r["source"] == src and r["match"] == "control"]
        costs = np.array([[cost(x, y) for y in ctrl] for x in exposed])
        a, b = linear_sum_assignment(costs)
        assert len(a) == len(exposed)
        for i, j in zip(a, b, strict=True):
            x = exposed[i].copy()
            y = ctrl[j].copy()
            y.update(slot=x["slot"], paired=x["id"], cost=float(costs[i, j]))
            x["paired"] = y["id"]
            assert y["cost"] < 1000
            chosen.extend([x, y])
    return population, chosen
