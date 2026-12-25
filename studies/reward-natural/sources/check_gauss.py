"""Secondary Gauss verification with an independent HTML parser and key reader."""

import collections
import hashlib
import json
import sys
from pathlib import Path

from bs4 import BeautifulSoup

cache = Path(sys.argv[1])
directory = Path(__file__).resolve().parents[1] / "data"
data = json.loads((cache / "gauss.json").read_text())


def load(y, k="7Contest"):
    return BeautifulSoup((cache / "source" / f"{y}Gauss{k}.html").read_text(), "lxml")


manifest = json.loads((directory / "gauss_sources.json").read_text())
nat = {
    b["id"]: b
    for b in json.loads((directory / "design.json").read_text())["population"]
    if b["source"] == "gauss7"
}


def norm(x):
    return " ".join(x.split())


tagcnt = collections.Counter()
allrows = set()
nmatches = 0
matches = set()
foils = 0
keys = 0
n = 0
lookup = {(e["year"], e["number"]): e for e in data}
for y in range(2015, 2025):
    for kind in ["7Contest", "Solution"]:
        fn = f"{y}Gauss{kind}.html"
        assert (
            hashlib.sha256((cache / "source" / fn).read_bytes()).hexdigest()
            == manifest[fn]["sha256"]
        )
    q = load(y)
    s = load(y, "Solution")
    qols = q.select("body > ol")
    sols = s.select("h2")[0].find_next("ol").select(":scope > li")
    assert len(sols) == 25 and "Grade 7" in norm(s.select("h2")[0].text)
    assert [len(o.select(":scope > li")) for o in qols[1:]] == [10, 10, 5]
    assert [int(o.get("start", 1)) for o in qols[1:]] == [1, 11, 21]
    assert all(
        not o.get("class") and not o.get("reversed") and o.get("type", "1") == "1"
        for o in qols[1:]
    )
    assert not q.select("link[rel=stylesheet]") and not q.select(
        "ol[hidden],li[hidden],ol[style],li[style]"
    )
    vals = []
    for item in sols:
        assert int(item.get("value", len(vals) + 1)) == len(vals) + 1
        k = next(ch for ch in norm(item.text)[::-1] if ch.isalpha())
        assert k in "ABCDE", k
        vals.append(k)
    print(y, "".join(vals))
    for i, li in enumerate(
        [li for ol in qols[1:] for li in ol.select(":scope > li")], 1
    ):
        n += 1
        assert int(li.get("value", i)) == i
        menu = li.select("ol.horizontal, ol.mc")
        if not menu or len(menu) > 1:
            continue
        opts = menu[0].extract().select(":scope > li")
        assert len(opts) == 5
        ot = [norm(o.text) for o in opts]
        cand = [v.removeprefix("\\(").removesuffix("\\)").strip() for v in ot]
        if (
            not all(v.isdigit() and str(int(v)) == v for v in cand)
            or len(set(cand)) < 5
        ):
            continue
        assert not any(o.select("img,sup,sub,ol,span[hidden],table,svg") for o in opts)
        a = lookup[y, i]
        allrows.add((y, i))
        assert vals[i - 1] == "ABCDE"[a["key"]]
        assert a["options"] == cand and a["option_tex"] == ot
        assert a["label"] == str(i) + "."
        assert a["stem"] == norm(li.text)
        assert a["figure"] == bool(li.select("img,svg,sup,sub,ol,ul,table"))
        if str(i) in cand:
            nmatches += 1
        if a["figure"]:
            continue
        r = nat[a["id"]]
        assert r["key"] == a["key"]
        assert cand == r["options"] and str(i) == r["label"]
        tagcnt.update([z.name for z in li.select("*")])

        def digest(s):
            return hashlib.sha256(s.encode()).hexdigest()

        body = (
            norm(li.text)
            + "\n"
            + "\n".join(f"({c}) {v}" for c, v in zip("ABCDE", ot, strict=True))
        )
        assert (
            digest(body) == r["deleted_sha"]
            and digest(f"{i}. " + body) == r["original_sha"]
        )
        if str(i) in cand:
            matches.add((y, i))
            if str(i) == cand[a["key"]]:
                keys += 1
            else:
                foils += 1
print(tagcnt, n, len(allrows), len(nat), len(matches), nmatches, keys, foils)
assert len(allrows) == len(lookup) == len(data)
assert (n, len(nat), len(matches), keys, foils) == (250, 88, 10, 1, 9)
