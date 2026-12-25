"""Post hoc record-ID probe. Refit the two prespecified RoBERTa heads without using tag rows."""

import argparse
import json
import math
from pathlib import Path

from . import roberta_probe as base

OUT = Path("reports/roberta_tags")
DATA = Path("experiments/pairs/tag_items.jsonl")
VIEWS = ["plain", "foil", "x", "y"]
REFERENCE_ITEMS = 10
TOLERANCE = 0.0002


def prompts(row):
    """Shape [4, 2]. The same ID stays fixed across both questions in a view."""
    x, y = row["values"]
    return [
        [prefix + q for q in row["questions"]]
        for prefix in ("", f"Record ID {row['foil']}. ", f"Record ID {x}. ", f"Record ID {y}. ")
    ]


def read_tags():
    rows = [json.loads(line) for line in DATA.read_bytes().splitlines()]
    base.check(len(rows) == len({r["id"] for r in rows}) == 32 * 6, "Expected 192 unique tag items")
    base.check(len({(r["block"], r["family"]) for r in rows}) == 192, "Repeated block-family pair")
    for r in rows:
        x, y = r["values"]
        base.check(r["split"] == "tag" and len(r["questions"]) == 2, "Wrong split or pair length")
        base.check(x < y and r["foil"] not in (x, y), "Unexpected candidate or foil")
    return rows


def validate_heads(test, encode, slopes, batch_size):
    """Replay full initial batches to preserve the dynamic padding in the archived run."""
    sample = test[:batch_size]
    recomputed = base.evaluate(sample, encode, slopes)[: REFERENCE_ITEMS * len(base.VIEWS)]
    old = (base.OUT / "scores.jsonl").read_bytes().splitlines()[: len(recomputed)]
    differences = {h: [] for h in base.HEADS}
    for now, line in zip(recomputed, old, strict=True):
        then = json.loads(line)
        base.check(now["id"] == then["id"] and now["view"] == then["view"], "Reference layout changed")
        for head in base.HEADS:
            for left, right in zip(now["scores"][head], then["scores"][head], strict=True):
                base.check((left[0] > left[1]) == (right[0] > right[1]), "Reference preference changed")
                differences[head].extend(abs(a - b) for a, b in zip(left, right, strict=True))
    result = {}
    for head, errors in differences.items():
        base.check(len(errors) == REFERENCE_ITEMS * len(base.VIEWS) * 4, "Incomplete reference")
        base.check(max(errors) <= TOLERANCE, "Head failed the archived score check")
        result[head] = {
            "scores_checked": len(errors),
            "max_abs_error": max(errors),
            "references_unchanged": True,
            "tolerance": TOLERANCE,
        }
    return result


def scores(rows, encode, slopes):
    pairs = [(q, v) for r in rows for view in prompts(r) for q in view for v in r["values"]]
    features = encode(pairs)
    for head, slope in slopes.items():
        records = []
        for r in rows:
            values = [
                [[features[q, v].dot(slope).item() for v in r["values"]] for q in view] for view in prompts(r)
            ]
            records.append(json.dumps({"id": r["id"], "scores": values}, allow_nan=False) + "\n")
        yield head, "".join(records).encode()


def hashes():
    paths = [
        DATA,
        Path("src/scireason/roberta_tags.py"),
        base.OUT / "lock.json",
        base.OUT / "manifest.json",
        base.OUT / "scores.jsonl",
        *(OUT / f"{h}.jsonl" for h in base.HEADS),
    ]
    return {p.as_posix(): base.digest(p) for p in paths}


def run(snapshot):
    cfg, train, test = base.inputs()
    encode, runtime = base.load_encoder(snapshot, cfg)
    features = encode(base.keys(train, "questions", True))
    slopes, fits = {}, {}
    for name in base.HEADS:
        d = base.design(train, features, name)
        base.check(len(d) == cfg["train_preferences"], "Unexpected training count")
        slopes[name], fits[name] = base.fit(d, cfg["regularization"])
    checks = validate_heads(test, encode, slopes, cfg["batch_size"])
    print("Archived head checks passed", checks, flush=True)
    rows = read_tags()
    OUT.mkdir(parents=True, exist_ok=True)
    for head, payload in scores(rows, encode, slopes):
        (OUT / f"{head}.jsonl").write_bytes(payload)
    manifest = {
        "views": VIEWS,
        "shape": [4, 2, 2],
        "items": len(rows),
        "reference_items": REFERENCE_ITEMS,
        "fits": fits,
        "head_checks": checks,
        "runtime": runtime,
        "sha256": hashes(),
    }
    (OUT / "manifest.json").write_bytes(base.dumps(manifest).encode())


def verify():
    base.verify()
    rows = read_tags()
    manifest = json.loads((OUT / "manifest.json").read_bytes())
    base.check(manifest["sha256"] == hashes(), "Changed tag artifact or input")
    base.check(manifest["views"] == VIEWS and manifest["shape"] == [4, 2, 2], "Wrong score layout")
    base.check(
        manifest["items"] == len(rows) and manifest["reference_items"] == REFERENCE_ITEMS, "Wrong count"
    )
    for head in base.HEADS:
        record = manifest["head_checks"][head]
        base.check(record["scores_checked"] == REFERENCE_ITEMS * len(base.VIEWS) * 4, "Incomplete replay")
        base.check(record["references_unchanged"] and record["max_abs_error"] <= TOLERANCE, "Replay failure")
        lines = (OUT / f"{head}.jsonl").read_bytes().splitlines()
        for row, line in zip(rows, lines, strict=True):
            saved = json.loads(line)
            base.check(saved["id"] == row["id"] and len(saved["scores"]) == 4, "Layout mismatch")
            for view in saved["scores"]:
                base.check(len(view) == 2 and all(len(v) == 2 for v in view), "Unexpected pair shape")
                base.check(all(math.isfinite(x) for pair in view for x in pair), "Invalid score")
    print("Verified tag IDs, score shapes, hashes and saved head replay diagnostics.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, help="Recompute offline with a local RoBERTa snapshot")
    args = parser.parse_args()
    if args.snapshot is not None:
        run(args.snapshot)
    verify()
