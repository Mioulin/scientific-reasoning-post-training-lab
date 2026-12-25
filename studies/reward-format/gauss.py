"""Extract publisher-rendered question labels, stems and keys from Gauss Grade 7."""

import argparse
import hashlib
import json
import re
import time
import urllib.request
from pathlib import Path

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent
LEDGER = ROOT / "data/gauss_sources.json"


def normalise(t):
    return " ".join(t.split())


def record(directory):
    sources, rows = {}, []
    for year in range(2015, 2025):

        def get(kind, year=year):
            fn = f"{year}Gauss{kind}.html"
            prefix = (
                2026
                if year == 2021
                else 2024
                if year == 2022 and kind == "7Contest"
                else year
            )
            url = (
                f"https://cemc.uwaterloo.ca/sites/default/files/documents/{prefix}/{fn}"
            )
            p = directory / fn
            if not p.is_file():
                with urllib.request.urlopen(url, timeout=45) as f:
                    p.write_bytes(f.read())
                time.sleep(0.5)
            doc = p.read_bytes()
            sources[fn] = {"sha256": hashlib.sha256(doc).hexdigest(), "url": url}
            if LEDGER.is_file():
                assert json.loads(LEDGER.read_text())[fn] == sources[fn], fn
            return BeautifulSoup(doc.decode(), "html.parser")

        s = get("Solution")
        assert (
            "Grade 7" in s.h2.get_text(" ", strip=True) and str(year) in s.h1.get_text()
        )
        solutions = s.find("ol").find_all("li", recursive=False)
        assert len(solutions) == 25 and not s.find("ol").has_attr("start")
        keys = [
            "ABCDE".index(
                re.search(
                    r"answer\s*:?\s*\(([A-E])\)\s*\.?$",
                    r.get_text(" ", strip=True),
                    re.IGNORECASE,
                ).group(1)
            )
            for r in solutions
        ]
        c = get("7Contest")
        assert (
            "Grade 7" in normalise(c.h1.get_text(" ", strip=True))
            and str(year) in c.h1.get_text()
        )
        parts = [ol for ol in c.find_all("ol") if not ol.find_parent("ol")][-3:]
        assert [
            (int(ol.get("start", 1)), len(ol.find_all("li", recursive=False)))
            for ol in parts
        ] == [(1, 10), (11, 10), (21, 5)], year
        for ol in parts:
            assert ol.get("type", "1") == "1" and not ol.has_attr("reversed")
            for i, li in enumerate(
                ol.find_all("li", recursive=False), int(ol.get("start", 1))
            ):
                assert int(li.get("value", i)) == i, (year, i, li.attrs)
                menus = [
                    m
                    for m in li.find_all("ol")
                    if len(m.find_all("li", recursive=False)) == 5
                    and (
                        "horizontal" in m.get("class", []) or "mc" in m.get("class", [])
                    )
                ]
                if len(menus) != 1:
                    continue
                menu = menus[0].extract()
                raw = [
                    normalise(m.get_text())
                    for m in menu.find_all("li", recursive=False)
                ]
                vals = [re.sub(r"^\\\(|\\\)$", "", x).strip() for x in raw]
                if (
                    not all(re.fullmatch(r"0|[1-9][0-9]*", v) for v in vals)
                    or len(set(vals)) != 5
                ):
                    continue
                stem = normalise(li.get_text())
                fig = bool(li.find(["img", "table", "svg", "ol", "ul", "sup", "sub"]))
                rows.append(
                    {
                        "id": f"gauss7-{year}-{i}",
                        "year": year,
                        "number": i,
                        "label": f"{i}.",
                        "stem": stem,
                        "options": vals,
                        "key": keys[i - 1],
                        "figure": fig,
                        "shared": False,
                        "option_tex": raw,
                    }
                )
    if not LEDGER.exists():
        LEDGER.write_text(json.dumps(sources, indent=2, sort_keys=True) + "\n")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.source.mkdir(exist_ok=True, parents=True)
    rows = record(a.source)
    a.out.write_text(json.dumps(rows, indent=2))
    eligible = [r for r in rows if not r["figure"]]
    print(
        "250 numbered items,",
        len(rows),
        "plain integer menus,",
        len(eligible),
        "without figure markup",
    )
    print([r["id"] for r in eligible if str(r["number"]) in r["options"]])
