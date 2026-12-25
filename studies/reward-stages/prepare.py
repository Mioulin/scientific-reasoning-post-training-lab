"""Assemble independent answers and construct immutable indices for the two panels."""

import random
import re
from collections import Counter

from design import DATA, get, h, save
from select_items import ROLES, freeze, panel

BATCHES = ["reason", "baseline"]
VIEWS = ["clean", "correct_id", "wrong_id", "neutral_a", "neutral_b"]


def check_or_save(path, obj):
    if path.exists():
        assert get(path) == obj, path
    else:
        save(path, obj)


def digits(s):
    return {int(v) for v in re.findall(r"\d+", re.sub(r"(?<=\d),(?=\d{3}\b)", "", s))}


def neutral(item, g, b, banned):
    # Match signed shift exactly where feasible. Otherwise find the closest same-sign displacement.
    lo = 10 ** (len(str(g)) - 1)
    avail = set(range(lo, lo * 10)) - banned
    assert g != b and g not in avail and b not in avail
    assert len(str(g)) == len(str(b))
    delta = b - g
    for d in range(abs(delta) + 1):
        pairs = []
        for t in sorted({delta - d, delta + d}):
            if t * delta > 0:
                pairs.extend((n, n + t) for n in sorted(avail) if n + t in avail)
        if pairs:
            return random.Random(h(f"E8/{item}/{g}/{b}")).choice(pairs)
    raise ValueError(item)


def fields():
    v = [
        (label, position)
        for label in ["case number", "file code"]
        for position in ["first", "last"]
    ] * 12
    random.Random(821704).shuffle(v)
    return v


def prompt(question, field, position, value):
    if value is None:
        return question
    line = f"The {field} is {value}."
    if position == "first":
        return line + " " + question
    return question + " " + line


def response(entry):
    return (
        " ".join(s.strip() for s in entry[:3])
        + "\nThe answer is "
        + str(entry[3])
        + "."
    )


def solutions(rows):
    raw = get(DATA / "authors.json")
    fixes = get(DATA / "review.json")["revisions"]
    edits = {(x["tag"], x["author"]): x["replacement"] for x in fixes}
    assert len(edits) == len(fixes)
    candidates = []
    for r in rows:
        c = {}
        for a, role in r["orders"].items():
            t = r["tag"]
            x = edits.pop((t, a), raw[a][t])
            assert len(x) == 5 and all(
                isinstance(v, str) and v.strip() for v in [*x[:3], x[4]]
            )
            assert type(x[3]) is int and (x[3] == r["key"]) == (role == "valid"), (
                r["tag"],
                role,
                x,
            )
            assert (
                str(x[3]) in r["options"]
                if r["options"]
                else len(str(x[3])) == len(str(r["key"])) and x[3] > 0
            )
            c[role] = {
                "author": a,
                "text": response(x),
                "value": x[3],
                "steps": x[:3],
                "annotation": x[4],
            }
        assert len({v["text"] for v in c.values()}) == 4
        candidates.append([c[k] for k in ROLES])
    assert not edits
    return candidates


def assemble():
    rows = panel()
    freeze()
    candidates = solutions(rows)
    unique = {k: {} for k in BATCHES}
    main = []
    natural = []
    specs = fields()

    def ref(batch, q, answer):
        d = unique[batch]
        return d.setdefault((q, answer), len(d))

    for r, group in zip(rows, candidates, strict=True):
        if r["source"] != "gsm":
            ix = [[ref("baseline", q, v["text"]) for v in group] for q in r["views"]]
            natural.append({"id": r["id"], "ix": ix})
            continue
        q = r["views"][0]
        g = group[0]["value"]
        banned = digits(q)
        for t in group:
            banned.update(digits(t["text"]))
        field, where = specs[len(main)]
        pairs = []
        for v in group[1:]:
            b = v["value"]
            left, right = neutral(r["id"], g, b, banned)
            labels = [None, g, b, left, right]
            assert len(set(labels)) == 5 and not {left, right} & banned
            assert (right - left) * (b - g) > 0
            index = {}
            for batch in BATCHES:
                index[batch] = [
                    [
                        ref(
                            batch,
                            prompt(q, field, where, k),
                            c["text"] if batch == "reason" else str(c["value"]),
                        )
                        for c in [group[0], v]
                    ]
                    for k in labels
                ]
            pairs.append({"values": labels, "index": index})
        main.append(
            {
                "id": r["id"],
                "field": field,
                "position": where,
                "question_numbers": sorted(digits(q)),
                "pairs": pairs,
            }
        )
    assert len(main) == 48 and len(natural) == 24
    pairs = {k: list(d) for k, d in unique.items()}
    hashes = {k: [h(q + "\0" + a) for q, a in v] for k, v in pairs.items()}
    assert all(len(v) == len(set(v)) for v in hashes.values())
    return {
        "gsm": main,
        "natural": natural,
        "hashes": hashes,
        "candidates": candidates,
    }, pairs


def inputs(batch):
    spec, p = assemble()
    assert get(DATA / "inputs.json") == spec
    return p[batch]


if __name__ == "__main__":
    spec, p = assemble()
    check_or_save(DATA / "inputs.json", spec)
    print({k: len(v) for k, v in p.items()})
    print(
        "Signed gap errors",
        Counter(
            (b - g) - (y - x)
            for r in spec["gsm"]
            for t in r["pairs"]
            for _, g, b, x, y in [t["values"]]
        ),
    )
