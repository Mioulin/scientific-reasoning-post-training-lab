"""Independent DOM check for five-integer menus, reading neither the embedded
question data nor the primary extractor. Run after amc8.py on the same cache.
"""

import html
import json
import re
import sys
from pathlib import Path


def visible(s):
    return html.unescape(re.sub("<[^>]+>", "", s)).strip()


def from_html(page):
    for row in page.split("Exam_examQuestionNumber__")[1:]:
        label = visible(row.split("</p>")[0].split('">')[-1])
        opts = []
        key = None
        for i, c in enumerate(row.split("Exam_examQuestionChoiceRow__")[1:]):
            if "Exam_correct__" in c.split("</button>")[0]:
                key = i
            c = c.split("</button>")[1].split("Exam_spaceAbove__")[0]
            fields = re.findall("<annotation.*?>(.*?)</annotation>", c, re.DOTALL)
            if len(fields) != 1 or not re.search("<mn>[^<]+</mn>", c):
                break
            x = fields[0].strip().removeprefix("\\ ").strip().replace("{,}", "")
            if not x.isdecimal() or str(int(x)) != x:
                break
            # No other words, qualifiers, units or symbols attached to numerals.
            if visible(c.split('<span class="katex"')[0]):
                break
            tail = visible(c.split("</math>")[-1]).split("<")[0]
            if re.search(r"[^0-9,\s]", tail):
                break
            opts.append(x)
        if len(opts) == 5:
            yield label, key, opts


def main(cache):
    labels = {}
    for year in range(1985, 2027):
        if year == 2021:
            continue
        p = cache / "raw" / f"amc8-{year}.html"
        for label, key, opts in from_html(p.read_text().split('id="__NEXT_DATA__"')[0]):
            k = f"{p.stem}-{label[:-1]}"
            assert k not in labels
            labels[k] = label, key, opts
    local = json.loads((cache / "amc8.json").read_text())
    base = {x["id"]: (x["label"], x["key"], x["options"]) for x in local}
    assert len(labels) == 580 and base == labels
    print(
        "All 580 printed labels, keys and integer menus agree with the rendered HTML."
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
