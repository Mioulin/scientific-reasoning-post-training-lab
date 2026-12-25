"""Replay a text-only census of unmodified GSM8K and MMLU test rows."""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent

# Identifier vocabulary supplemented by a noun and number concordance in these files.
PREFIX = re.compile(
    r"(?im)^\s*(?:(?:q(?:uestion)?|problem|item|exercise|ex|no)\s*\.?\s*)?"
    r"[(\[]?\d{1,6}\s*[\]:.)-](?!\d)"
)
REFERENCE = re.compile(
    r"(?i)#\s*\d|\b(?:id|identifier|record|file|ref(?:erence)?|accession|code|"
    r"case|serial|index|number|no|question|task|exercise|page|problem|example|"
    r"exam|item|table|figure|fig|appendix|chapter|section|ticket|order|label|"
    r"entry|batch|trial|sample|session|document|part|version|tag|q)\b"
    r"\s*(?:(?:number|code|no|id|is)\b\s*){0,2}[.\-:#]?\s*\d"
)
LABEL = re.compile(
    r"(?i)\b(?:grade|class|room|floor|building|unit|type|group|model|stage|"
    r"line|row|column|team|container|statement|step|point|day|route|highway|"
    r"box|horse|bus|train|car|race|widgeteer|widgetmaster|street|test|"
    r"observ(?:ation|er)|subject|experiment|sample|plan|person|machine|"
    r"tube|plate|labelled|labeled|numbered|player|card|product|figure|level)\b"
    r"\s*(?:(?:from|number|no|id)\b\s*)?[.\-:#]?\s*\d"
)
SCAN = {"prefix": PREFIX, "reference": REFERENCE, "label": LABEL}

# Exclude algebraic suffixes, text-valued keys, calendar artefacts, fractions and decimals.
POSITIVE = re.compile(r"(?:[1-9][0-9]{0,2}(?:,[0-9]{3})+|[1-9][0-9]*)")
UNITS = set(
    """
N|%|m|Hz|°|minutes|s|cm|V|m/s|nm|km/h|W|eV|A|°C|lines|µF|miles|days|N/kg|
J out of the system|μN|A*N/V|μC|m/s down|times as much|times greater|J|Kelvin|
times brighter|Earth days|years|K|million km|electrons on the left|torr|MVA|min|
inches|parts|cans|birds|boxes|seniors|hours|qt|meters|feet|students|stickers|
gallons|square miles per county|subjects|words per minute|problems per minute|
horses|square feet|bouquets|pounds|points|ppm|push-ups|books|yards^2|m/s^2
""".strip()
    .replace("\n", "")
    .split("|")
)


def positive(text):
    text = text.strip().removesuffix(".")
    m = POSITIVE.match(text)
    if not m:
        return ""
    unit = text[m.end() :].strip()
    if unit and unit not in UNITS:
        return ""
    return m[0].replace(",", "")


def tokens(q):
    q = re.sub(r"(?<=\d),(?=\d{3}\b)", "", q)
    return set(re.findall(r"(?<![\d.])\d+(?!\d|\.\d)", q))


def source(directory):
    files = json.loads((HERE / "sources.json").read_text())
    assert len(files) == 12
    for filename, spec in files.items():
        f = directory / filename
        assert hashlib.sha256(f.read_bytes()).hexdigest() == spec["sha256"], filename
        gsm = filename == "gsm8k.jsonl"
        if gsm:
            items = [json.loads(x) for x in f.read_text(encoding="utf8").splitlines()]
        else:
            items = pq.read_table(f).to_pylist()
        for i, t in enumerate(items):
            key = (
                t["answer"].split("####")[-1].strip()
                if gsm
                else t["choices"][t["answer"]].strip()
            )
            foils = (
                []
                if gsm
                else [v for j, v in enumerate(t["choices"]) if j != t["answer"]]
            )
            yield f"{f.stem}:{i}", t["question"], key, foils


def fields():
    with (HERE / "decisions.csv").open(encoding="utf8") as file:
        review = {}
        for r in csv.DictReader(file):
            k = (r["row"], r["screen"])
            assert k not in review
            review[k] = r
    return review


def census(directory):
    review = fields()
    rows = []
    for i, q, k, foils in source(directory):
        num = positive(k)
        hit = num in tokens(q)
        flags = [f for f, p in SCAN.items() if p.search(q)]
        marker = review.pop((i, "marker")) if flags else {}
        repeat = review.pop((i, "overlap")) if hit else {}
        candidates = marker.get("labels", "").split()
        explicit = marker.get("role") == "metadata" or repeat.get("role") == "metadata"
        if hit and num in candidates:
            assert repeat.get("role") == marker.get("role")
        assert all(
            re.search(r"(?<!\d)" + re.escape(tag) + r"(?!\d)", q) for tag in candidates
        )
        mmlu = not i.startswith("gsm8k:")
        rows.append(
            {
                "row": i,
                "sha256": hashlib.sha256(q.encode()).hexdigest(),
                "eligible": int(bool(num)),
                "bare_integer": int(bool(POSITIVE.fullmatch(k))),
                "digit_overlap": int(hit),
                "marker_screen": "|".join(flags),
                "marker_role": marker.get("role", ""),
                "overlap_role": repeat.get("role", ""),
                "numeric_labels": " ".join(tag for tag in candidates if tag.isdigit()),
                "metadata": int(explicit),
                "key_hits_label": int(num in candidates) if num else "",
                "key_hits_metadata": int(explicit and num in candidates) if num else "",
                "distractor_hits_label": int(
                    any(positive(f) in candidates for f in foils)
                )
                if mmlu
                else "",
            }
        )
    assert not review
    return rows


def summary(scope, rows):
    return {
        "scope": scope,
        "rows": len(rows),
        "distinct_stems": len({r["sha256"] for r in rows}),
        "eligible": sum(r["eligible"] for r in rows),
        "distinct_eligible_stems": len({r["sha256"] for r in rows if r["eligible"]}),
        "bare_integer": sum(r["bare_integer"] for r in rows),
        "digit_overlap": sum(r["digit_overlap"] for r in rows),
        "bare_overlap": sum(r["bare_integer"] * r["digit_overlap"] for r in rows),
        "distinct_overlap_stems": len(
            {r["sha256"] for r in rows if r["digit_overlap"]}
        ),
        "marker_screen": sum(bool(r["marker_screen"]) for r in rows),
        "prefix": sum("prefix" in r["marker_screen"] for r in rows),
        "metadata": sum(r["metadata"] for r in rows),
        "broader_numeric_labels": sum(bool(r["numeric_labels"]) for r in rows),
        "eligible_with_numeric_label": sum(
            bool(r["numeric_labels"]) and r["eligible"] for r in rows
        ),
        "key_hits_label": sum(r["key_hits_label"] == 1 for r in rows),
        "key_hits_metadata": sum(r["key_hits_metadata"] == 1 for r in rows),
        "distractor_hits_label": sum(r["distractor_hits_label"] == 1 for r in rows)
        if any(r["distractor_hits_label"] != "" for r in rows)
        else "",
    }


def export(out, path, rows):
    path = out / path
    with path.open("w", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Directory containing the 12 original data files",
    )
    ap.add_argument(
        "--out", type=Path, required=True, help="Directory for regenerated CSV tables"
    )
    args = ap.parse_args()
    rows = census(args.source)
    assert len({r["row"] for r in rows}) == len(rows)
    gsm = [r for r in rows if r["row"].startswith("gsm8k:")]
    mmlu = [r for r in rows if not r["row"].startswith("gsm8k:")]
    result = [summary("all", rows), summary("gsm8k", gsm), summary("mmlu", mmlu)]
    for s in sorted({r["row"].split(":")[0] for r in mmlu}):
        result.append(summary(s, [r for r in mmlu if r["row"].startswith(s + ":")]))
    args.out.mkdir(exist_ok=True, parents=True)
    export(args.out, "rows.csv", rows)
    export(args.out, "counts.csv", result)
    print(json.dumps(result[0], indent=2))


if __name__ == "__main__":
    main()
