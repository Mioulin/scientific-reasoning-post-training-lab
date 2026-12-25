"""Trace visible AMC 8 question numbers, archive keys and option values.

Run 'python amc8.py /path/to/cache' to verify sources and produce amc8.json
locally. Keep the source text and HTML cache out of distributed archives.
"""

import hashlib
import html
import json
import re
import sys
import time
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
YEARS = [y for y in range(1985, 2027) if y != 2021]
ORIGIN = "https://live.poshenloh.com/past-contests"
SHARED = {1998: 15, 1999: 17, 2001: 7, 2002: 8, 2003: 8, 2006: 14}
CHOICES = "abcde"


def digest(b):
    return hashlib.sha256(b).hexdigest()


def dump(data):
    return (
        json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode()


def fetch(folder, name, url):
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / f"{name}.html"
    if not p.exists():
        req = Request(
            url,
            headers={
                "User-Agent": "Python/3.12 (educational data audit; individual GETs)"
            },
        )
        with urlopen(req, timeout=40) as r:
            b = r.read()
        p.write_bytes(b)
        time.sleep(1.0)
    return p.read_bytes()


def integer(x):
    s = x.strip().removeprefix(r"\(").removesuffix(r"\)").strip()
    s = s.removeprefix("\\ ").strip().replace("{,}", ",")
    if re.fullmatch(r"(0|[1-9][0-9]*|[1-9][0-9]{0,2}(?:,[0-9]{3})+)", s):
        return s.replace(",", "")
    return None


def plain(stem):
    # Strip layout tags only. Preserve all maths, including arrays and alignment.
    s = re.sub(r"<li>", "\n", stem)
    s = re.sub(r"</?(?:ul|li|strong|b|i)>", "", s)
    s = re.sub(r"<sub>(.*?)</sub>", r"_{\1}", s)
    return html.unescape(s.strip())


def markup(s):
    return [
        html.unescape(x).strip()
        for x in re.findall(
            r'<annotation encoding="application/x-tex">(.*?)</annotation>', s, re.DOTALL
        )
    ]


def maths(s):
    return [x.strip() for x in re.findall(r"\\(?:\(|\[)(.*?)\\(?:\)|\])", s, re.DOTALL)]


class Texts(HTMLParser):
    def __init__(self):
        super().__init__()
        self.depth = 0
        self.parts = []

    def handle_data(self, data):
        if not self.depth:
            self.parts.append(data)

    def handle_starttag(self, tag, attrs):
        if tag == "span" and (self.depth or dict(attrs).get("class") == "katex"):
            self.depth += 1

    def handle_endtag(self, tag):
        if tag == "span" and self.depth:
            self.depth -= 1


def compact(s):
    return re.sub(r"\s+", "", s)


def check_prose(text, stem):
    raw = re.sub(r"\\(?:\(|\[)(.*?)\\(?:\)|\])", "", text, flags=re.DOTALL)
    parser = Texts()
    parser.feed(stem.split("</p>", 1)[1])
    seen = compact("".join(parser.parts))
    parser = Texts()
    parser.feed(raw)
    expected = compact("".join(parser.parts))
    assert seen == expected


def extract(b, year):
    page = b.decode("utf-8")
    js = page.split('id="__NEXT_DATA__" type="application/json">')[1].split(
        "</script>"
    )[0]
    source = json.loads(js)["props"]["pageProps"]
    assert source["contest"] == "amc8" and int(source["year"]) == year
    blocks = re.split(r'Exam_examQuestionNumber__\w+">', page)[1:]
    questions = source["baseQuestions"]
    assert len(blocks) == len(questions) == 25
    for i, (q, block) in enumerate(zip(questions, blocks, strict=True), 1):
        # Read the actual printed label. i is only a cross-check.
        label = block.split("</p>")[0].replace("<!-- -->", "")
        assert label == f"{i}."
        num = int(label[:-1])
        bits = block.split("Exam_examQuestionChoiceRow__")
        assert len(bits) == 6
        correct = [
            k for k, x in enumerate(bits[1:]) if "Exam_correct__" in x.split(">")[1]
        ]
        key = CHOICES.index(q["answer"])
        assert correct == [key]
        for k, (ch, part) in enumerate(zip(CHOICES, bits[1:], strict=True)):
            if key != k:
                assert f">{ch}</button>" in part
            rendered = part.split("Exam_spaceAbove__")[0]
            assert markup(rendered)[: len(maths(q[ch]))] == maths(q[ch]), (
                year,
                num,
                ch,
            )
        text = q["question"]
        assert maths(text) == markup(bits[0])
        opts = [q[ch] for ch in CHOICES]
        vals = [integer(x) for x in opts]
        if all(vals):
            assert len(set(vals)) == 5
            if q.get("answerFillIn"):
                assert integer(q["answerFillIn"]) == vals[key]
        shared = year in SHARED and 0 <= i - SHARED[year] <= 2
        if year in SHARED and i == SHARED[year]:
            assert text.startswith("Problems ")
        media = bool(re.search(r"<(?:img|table|svg)\b", text))
        if all(vals) and not shared and not media:
            check_prose(text, bits[0])
        yield {
            "id": f"amc8-{year}-{num}",
            "year": year,
            "number": num,
            "label": label,
            "stem": plain(text),
            "options": vals,
            "option_tex": opts,
            "key": key,
            "figure": media,
            "shared": shared,
            "match": "gold"
            if str(num) == vals[key]
            else "wrong"
            if str(num) in vals
            else "none",
            "source_digest": digest(dump([label, text, opts, key])),
        }


def build(cache):
    html_dir = cache / "raw"
    index = fetch(html_dir, "index", ORIGIN)
    listed = sorted(
        {
            int(y)
            for y in re.findall(
                r'href="/past-contests/amc8/([0-9]{4})"', index.decode()
            )
            if 1985 <= int(y) <= 2026
        }
    )
    assert listed == YEARS
    sources = [
        {
            "url": ORIGIN,
            "html_sha256": digest(index),
            "question_sha256": digest(dump(listed)),
        }
    ]
    rows = []
    for y in YEARS:
        url = f"{ORIGIN}/amc8/{y}/solutions"
        b = fetch(html_dir, f"amc8-{y}", url)
        group = list(extract(b, y))
        rows.extend(group)
        sources.append(
            {
                "url": url,
                "html_sha256": digest(b),
                "question_sha256": digest(dump(group)),
            }
        )
    assert len(rows) == 1025
    census = []
    for r in rows:
        row = {
            k: r[k]
            for k in ("id", "label", "figure", "shared", "match", "source_digest")
        }
        row["integer_key"] = bool(r["options"][r["key"]])
        row["integer_options"] = sum(map(bool, r["options"]))
        census.append(row)
    menus = [r for r in rows if all(r["options"])]
    clean = [r for r in menus if not r["figure"] and not r["shared"]]
    assert len({r["stem"] for r in clean}) == len(clean)
    for tag, subset in {
        "all": rows,
        "numeric_key": [r for r in rows if r["options"][r["key"]]],
        "menus": menus,
        "text_only": [r for r in menus if not r["figure"]],
        "clean": clean,
    }.items():
        print(tag, len(subset), dict(Counter(r["match"] for r in subset)))
    return sources, census, menus


def main(cache):
    sources, census, menus = build(cache)
    ref = json.loads((HERE / "amc8_sources.json").read_text())
    for a, b in zip(ref, sources, strict=True):
        assert a["url"] == b["url"] and a["question_sha256"] == b["question_sha256"], a
        if a["html_sha256"] != b["html_sha256"]:
            print("Page shell changed, extracted records unchanged", a["url"])
    assert dump(census) == (HERE / "amc8_census.json").read_bytes()
    (cache / "amc8.json").write_bytes(dump(menus))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
