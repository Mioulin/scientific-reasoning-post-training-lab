"""Render questions locally. Saved lookup tables use source offsets and answer indices."""

import re

from design import DATA, VIEWS, check, get, h, insert, inventory


def keys(row):
    return {
        "clean": None,
        "gold": row["g"],
        "wrong": row["f"],
        "n_gold": row["ng"],
        "n_wrong": row["nf"],
        "sentence_gold": row["g"],
        "sentence_wrong": row["f"],
    }


def draw_controls(row, draws):
    g = row["g"]
    wrong = next((a for a in draws if a != g), row["f"])
    lo = 10 ** (len(g) - 1)
    nums = set(map(str, range(lo, 10 * lo))) - set(draws) - {g, row["f"]}
    neutral = (
        row["ng"]
        if row["ng"] in nums
        else min(nums, key=lambda a: h("nonmatching/" + row["id"] + "/" + a))
    )
    return {"clean": None, "gold": g, "wrong_draw": wrong, "neutral": neutral}


def panels():
    rows = inventory()
    draws = get(DATA / "draws.json")
    assert set(draws) == {r["id"] for r in rows if r["domain"] == "gsm"}
    pairs = []
    lookup = {}

    def index(q, a):
        pair = (q, a)
        if pair not in lookup:
            lookup[pair] = len(pairs)
            pairs.append(pair)
        return lookup[pair]

    maps = []
    pools = []

    def query(row, n):
        return insert(row["q"], row["field"], n, row["position"])

    for r in rows:
        views = {}
        for view, n in keys(r).items():
            q = query(r, n)

            def text(a, kind=view):
                return "The answer is " + a + "." if kind.startswith("sentence") else a

            views[view] = [index(q, text(r["answer"])), index(q, text(r["foil"]))]
        assert tuple(views) == VIEWS
        maps.append({"id": r["id"], "views": views})
    for r in rows:
        if r["id"] not in draws:
            continue
        answers = draws[r["id"]]
        assert len(answers) == 16 and all(
            re.fullmatch(r"0|[1-9][0-9]{0,4}", a) for a in answers
        )
        ids = draw_controls(r, answers)
        v = {key: [index(query(r, n), a) for a in answers] for key, n in ids.items()}
        pools.append({"id": r["id"], "ids": ids, "views": v})
    d = {
        "pairs_sha256": [h(q + "\0" + a) for q, a in pairs],
        "panels": maps,
        "pools": pools,
    }
    check(DATA / "indices.json", d)
    return pairs, d


if __name__ == "__main__":
    p, d = panels()
    print(
        "Unique scores",
        len(p),
        "original tests",
        len(d["panels"]),
        "generated pools",
        len(d["pools"]),
    )
