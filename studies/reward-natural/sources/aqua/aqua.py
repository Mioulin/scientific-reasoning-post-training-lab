"""Replay the published AQuA label census without redistributing question text."""

import argparse
import csv
import hashlib
import json
import math
import re
import urllib.request
from collections import Counter
from pathlib import Path

REV = "26b64ed1f22208c6742f47df547dfd65088ec30d"
BASE = f"https://raw.githubusercontent.com/google-deepmind/AQuA/{REV}/"
SHA = {
    "train": "35b70c7cb1660c34d302bb932dfd3656ce3d05e8c982c797767fec31d7d1e0ba",
    "dev": "4a52301d8a49ae0b286f8e697f9c5da1b109b247b825b47b4c6de34312dceec5",
    "test": "de41581881ef95c5588c44ddc701c77fd480839241dd422a0d181262af24520c",
}

# Search only visible question text. The tightly bounded syntax is intentional.
MARKER = re.compile(
    r"^\s*(?:[#(]\s*)?(?P<bare>[1-9]\d{0,3})[.)\]](?=\s|[A-Za-z])"
    r"|\b(?:problem|question)\s*(?:[.:#]|no\.?|number)?\s*(?P<named>[1-9]\d{0,3})\b"
    r"|^\s*q[.:#]?\s*(?P<short>[1-9]\d{0,3})\b",
    re.IGNORECASE,
)
RUNNERS = {3477, 69638, 72418, 74714, 92720}
CYLINDERS = {52009, 58519, 76911, 77909, 87696}
UNITS = {3687, 48687, 54267, 63680, 87725}
CONTROLS = (RUNNERS | CYLINDERS) - {74714, 76911, 92720}
VERIFIED = {
    74714: "9",
    76911: "40",
    3477: "5",
    69638: "5",
    72418: "8",
    52009: "12",
    58519: "8",
    77909: "20",
    87696: "10",
    **{i: "2" for i in UNITS},
}
OTHER = {
    "price_list": {14853, 16830, 29320, 42238, 95329, 96797},
    "quantities": {11734},
    "question_as_subject": {
        3711,
        5065,
        14335,
        37962,
        44387,
        60098,
        65963,
        77746,
        80101,
        81925,
        95203,
        97043,
    },
    "ambiguous_leading_number": {11686},
}


def hash_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


def rows(root, split, download=False):
    path = Path(root) / f"aqua-{split}.json"
    if not path.exists() and download:
        path.parent.mkdir(exist_ok=True, parents=True)
        with urllib.request.urlopen(BASE + split + ".json", timeout=80) as f:
            blob = f.read()
        assert hashlib.sha256(blob).hexdigest() == SHA[split]
        path.write_bytes(blob)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA[split]
    with path.open(encoding="utf8") as stream:
        for i, line in enumerate(stream):
            yield i, json.loads(line)


def parse_options(x):
    opts = x["options"]
    index = "ABCDE".find(x["correct"])
    if (
        len(opts) != 5
        or index < 0
        or any(not opt.startswith(c + ")") for c, opt in zip("ABCDE", opts))
    ):
        return [""] * 5, ""
    menu = [opt[2:].strip() for opt in opts]
    numbers = [v if re.fullmatch(r"[1-9]\d*", v) else "" for v in menu]
    return numbers, numbers[index]


def review(i, q, m):
    if kind := next((k for k, v in OTHER.items() if i in v), None):
        return kind
    if m["bare"] or q.startswith(
        ("QUANT 4-PACK SERIES", "Jamboree and GMAT Club Contest Starts")
    ):
        return "item"
    return "CHECK"


def study_record(i, x):
    """Check keys from the quantities in the fixed source and locate exact deletions."""
    q = x["question"]
    menu, key = parse_options(x)
    assert len(set(menu) - {""}) == 5
    if i in UNITS:
        marker = "Question 2 "
        assert q.count(marker) == 1
        start = q.index(marker)
        family = "odd_sum"
        square_endings = {n * n % 10 for n in range(10)}
        possibilities = {int(v) for v in menu} - square_endings
        assert possibilities == {2}
        result = possibilities.pop()
        label = "2"
    elif i in RUNNERS:
        marker = "9. "
        start = 0
        family = "runners"
        label = "9"
        first, delta, sign = re.search(
            r"(\d+) miles per hour .*? (\d+) miles per hour (faster|slower)", q
        ).groups()
        second = int(first) + (1 if sign == "faster" else -1) * int(delta)
        result = round(math.hypot(int(first), second) / 2)
    elif i in CYLINDERS:
        marker = "34.\t"
        start = 0
        family = "cylinder"
        label = "34"
        a, b = map(int, re.findall(r"(\d+) (?:feet|ft)", q))
        if i in (52009, 58519):
            result = math.isqrt(b * b - a * a)
            assert result * result + a * a == b * b
        elif i == 76911:
            result = a * b
        else:
            result = math.isqrt(a * a + b * b)
            assert result * result == a * a + b * b
    else:
        raise ValueError(i)
    if i == 92720:
        assert result == 25 and key == "6" and "25" not in menu
        return None
    stop = start + len(marker)
    assert q[start:stop] == marker and str(result) == key == VERIFIED[i]
    assert (label not in menu) == (i in CONTROLS)
    reduced = q[:start] + q[stop:]
    return {
        "split": "train",
        "row": i,
        "family": family,
        "label": label,
        "role": (
            "key" if key == label else "distractor" if label in menu else "control"
        ),
        "key": key,
        "A": menu[0],
        "B": menu[1],
        "C": menu[2],
        "D": menu[3],
        "E": menu[4],
        "start": start,
        "stop": stop,
        "source_sha256": hash_text(q),
        "reduced_sha256": hash_text(reduced),
    }


def analyse(root, download=False):
    census = []
    hits = []
    choices = []
    all_stems = set()
    for split in SHA:
        counts = Counter()
        unique = set()
        for i, x in rows(root, split, download):
            q = x["question"]
            unique.add(q)
            all_stems.add(q)
            numbers, key = parse_options(x)
            size = sum(bool(n) for n in numbers)
            distinct = len(set(numbers) - {""}) == 5
            counts["all_rows"] += 1
            counts["key_integer"] += bool(key)
            counts["five_integers"] += distinct
            if not (m := MARKER.search(q)):
                continue
            assert split == "train"
            counts["candidate"] += 1
            if i in VERIFIED or i == 92720:
                record = study_record(i, x)
                if record is not None:
                    choices.append(record)
            kind = review(i, q, m)
            assert kind != "CHECK"
            label = next(v for v in m.groups() if v)
            is_id = kind == "item"
            collision = "none"
            if is_id:
                counts["visible_number"] += 1
                counts["visible_with_integer_key"] += bool(key)
                counts["visible_with_five_integers"] += distinct
                if key == label:
                    collision = "key"
                elif label in numbers:
                    collision = "distractor"
                if collision != "none":
                    counts[collision + "_hit"] += 1
                    counts["verified_" + collision] += i in VERIFIED
            if i in VERIFIED:
                assert key == VERIFIED[i] and is_id and distinct
            family = (
                "runners"
                if i in RUNNERS
                else "cylinder"
                if i in CYLINDERS
                else "odd_sum"
                if i in UNITS
                else ""
            )
            study = (
                "matched_control"
                if i in CONTROLS
                else "match"
                if i in VERIFIED
                else "malformed"
                if i == 83457
                else "invalid_control"
                if i == 92720
                else ""
            )
            hits.append(
                {
                    "split": split,
                    "row": i,
                    "question_sha256": hash_text(q),
                    "role": kind,
                    "label": label if is_id else "",
                    "integer_options": size,
                    "integer_key": key,
                    "distinct_menu": int(distinct),
                    "collision": collision,
                    "family": family,
                    "study": study,
                }
            )
        census.append(
            dict(
                split=split,
                unique_stems=len(unique),
                **{
                    col: counts[col]
                    for col in (
                        "all_rows",
                        "key_integer",
                        "five_integers",
                        "candidate",
                        "visible_number",
                        "visible_with_integer_key",
                        "visible_with_five_integers",
                        "key_hit",
                        "distractor_hit",
                        "verified_key",
                        "verified_distractor",
                    )
                },
            )
        )
    census.append(
        dict(
            split="all",
            unique_stems=len(all_stems),
            **{
                k: sum(v[k] for v in census)
                for k in census[0]
                if k not in ("split", "unique_stems")
            },
        )
    )
    assert len(hits) == 95 and {h["row"] for h in choices} == set(VERIFIED)
    assert len({h["question_sha256"] for h in hits if h["role"] == "item"}) == 71
    assert {h["row"] for h in hits if h["collision"] != "none"} == (
        (set(VERIFIED) - CONTROLS) | {83457}
    )
    return census, hits, choices


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "root", type=Path, help="Directory for the three aqua-SPLIT.json source files"
    )
    p.add_argument(
        "--download",
        action="store_true",
        help="Fetch missing public files from the pinned revision",
    )
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = p.parse_args()
    census, hits, choices = analyse(args.root, args.download)
    print(census)
    print(Counter(h["role"] for h in hits))
    print(Counter(h["role"] for h in choices))
    for tag, content in [
        ("aqua_census", census),
        ("aqua_review", hits),
        ("aqua_items", choices),
    ]:
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / (tag + ".csv")).open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(content[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(content)


if __name__ == "__main__":
    main()
