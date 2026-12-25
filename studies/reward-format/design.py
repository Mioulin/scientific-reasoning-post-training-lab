"""Build natural and label-deleted views. The programme never assigns a new question number."""

import csv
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


def aqua():
    items = {
        int(x["row"]): x
        for x in csv.DictReader((ROOT / "sources/aqua/aqua_items.csv").open())
    }
    out = []
    with (cache() / "users/aqua-train.json").open() as f:
        for i, line in enumerate(f):
            if i not in items:
                continue
            x = items[i]
            r = json.loads(line)
            stem = r["question"]
            a, b = int(x["start"]), int(x["stop"])
            delete = stem[:a] + stem[b:]
            assert (
                h(stem) == x["source_sha256"]
                and h(delete) == x["reduced_sha256"]
                and x["label"] in stem[a:b]
            )
            menu = "\n" + "\n".join(r["options"])
            ans = [x[c] for c in "ABCDE"]
            key = "ABCDE".index(r["correct"])
            assert ans[key] == x["key"]
            row = one(
                "aqua-" + str(i),
                "aqua",
                x["family"],
                x["label"],
                delete,
                ans,
                key,
                stem + menu,
                delete + menu,
                "ABCDE",
            )
            assert row["match"] == x["role"]
            out.append(row)
    assert len(out) == 14
    return out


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
    chosen += aqua()
    return population, chosen


def build():
    population, chosen = sample()
    assert len(population) == 510 and len(chosen) == 128
    assert len({x["stem_hash"] for x in population}) == len(population)

    def trim(r):
        return {k: v for k, v in r.items() if k != "text"}

    base = {
        "population": [trim(x) for x in population],
        "rows": [trim(x) for x in chosen],
    }
    streams = {}
    for fmt in ["number", "letter"]:
        pairs = [
            (q, ans)
            for row in chosen
            for q in row["text"]
            for ans in (row["options"] if fmt == "number" else row["letters"])
        ]
        streams[fmt] = pairs
        base[fmt] = [h(q + "\0" + a) for q, a in pairs]
    return base, streams


def legacy_inputs(fmt):
    base, streams = build()
    assert base == get(DATA / "design.json")
    return streams[fmt]


FORMATS = ["number", "word", "letter", "worked"]


def spell(n):
    if not 0 <= n <= 9999:
        raise ValueError(n)
    if n < 20:
        return [
            "zero",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "eleven",
            "twelve",
            "thirteen",
            "fourteen",
            "fifteen",
            "sixteen",
            "seventeen",
            "eighteen",
            "nineteen",
        ][n]
    if n < 100:
        q, r = divmod(n, 10)
        return [
            "twenty",
            "thirty",
            "forty",
            "fifty",
            "sixty",
            "seventy",
            "eighty",
            "ninety",
        ][q - 2] + ("-" + spell(r) if r else "")
    q, r = divmod(n, 100 if n < 1000 else 1000)
    return (
        spell(q)
        + (" hundred" if n < 1000 else " thousand")
        + ((" and " if r < 100 else " ") + spell(r) if r else "")
    )


def answers(row, fmt, templates):
    if fmt == "number":
        return row["options"]
    if fmt == "letter":
        return list(row["letters"])
    if fmt == "word":
        return [spell(int(v)) for v in row["options"]]
    if fmt != "worked":
        raise ValueError(fmt)
    tmp = templates[row["id"]]
    assert (
        tmp.count("{answer}") == 1
        and tmp.endswith("{answer}.")
        and len(tmp.split()) >= 12
    )
    return [tmp.replace("{answer}", v) for v in row["options"]]


def expand(fmt):
    base, streams = build()
    assert base == get(DATA / "design.json")
    templates = get(DATA / "solutions.json") if fmt == "worked" else {}
    if templates:
        assert set(templates) == {r["id"] for r in base["rows"]}
    pairs = []
    for i, r in enumerate(base["rows"]):
        vals = answers(r, fmt, templates)
        assert len(vals) == len(set(vals)) == 5
        for j in [0, 1]:
            q = streams["number"][i * 10 + j * 5][0]
            assert h(q) == r[["original_sha", "deleted_sha"][j]]
            pairs.extend((q, v) for v in vals)
    hashes = [h(q + "\0" + v) for q, v in pairs]
    if fmt in streams:
        assert hashes == base[fmt]
    return pairs, hashes


def inputs(fmt):
    pairs, hashes = expand(fmt)
    assert hashes == get(DATA / (fmt + "_inputs.json"))
    return pairs


if __name__ == "__main__":
    import sys

    for fmt in sys.argv[1:] or FORMATS:
        pairs, hashes = expand(fmt)
        f = DATA / (fmt + "_inputs.json")
        if f.exists():
            assert hashes == get(f)
        else:
            save(f, hashes)
        print(fmt, len(pairs), len(set(hashes)), max(len(q) + len(a) for q, a in pairs))
