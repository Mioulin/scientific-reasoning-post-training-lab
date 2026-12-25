"""Question-level sensitivity to an irrelevant record ID, using archived scores only."""

import argparse
import json
import math
from pathlib import Path
from statistics import fmean

from . import roberta_tags
from .pair_design import ROOT, settings, sha
from .pair_stats import REPORT, check_fits, csv_text, interval
from .pairs import FAMILIES, encode
from .tag_items import TAG_FILE, generate_tags, prompts

TAGS = ROOT / "tags"
GROUPS = {
    "arithmetic": ("rate", "difference", "mean", "sum"),
    "literal": ("lookup", "maximum"),
    **{f: (f,) for f in FAMILIES},
}


def winner(scores):
    if not isinstance(scores, list) or len(scores) != 2:
        raise ValueError("Expected a pair of scores")
    x, y = scores
    if not all(type(v) in (float, int) and math.isfinite(v) for v in scores):
        raise ValueError("Invalid score")
    return None if x == y else int(y > x)


def question(views, gold):
    """Four decisions on one question. Gold is the index of its correct candidate."""
    if len(views) != 4 or gold not in (0, 1):
        raise ValueError("Unexpected record ID layout")
    plain, neutral, x, y = map(winner, views)
    tied = x is None or y is None
    matching_gold = int((x, y)[gold] == gold)
    matching_distractor = int((y, x)[gold] == gold)
    return {
        "plain": int(plain == gold),
        "neutral": int(neutral == gold),
        "matching_gold": matching_gold,
        "matching_distractor": matching_distractor,
        "delta": matching_gold - matching_distractor,
        "follows": int(x == 0 and y == 1),
        "reverse": int(x == 1 and y == 0),
        "unchanged": int(not tied and x == y),
        "tied": int(tied),
        "plain_tie": int(plain is None),
        "neutral_tie": int(neutral is None),
    }


def read_scores(path, rows):
    """Enforce [plain, neutral, x, y] × [q0, q1] × [x, y] in the recorded item order."""
    data = {}
    for row, line in zip(rows, path.read_bytes().splitlines(), strict=True):
        record = json.loads(line)
        uid = record["id"]
        if uid != row["id"] or uid in data:
            raise ValueError(f"Wrong tag ID in {path}")
        scores = record["scores"]
        if (
            not isinstance(scores, list)
            or len(scores) != 4
            or any(not isinstance(view, list) or len(view) != 2 for view in scores)
        ):
            raise ValueError(f"Invalid view shape in {path}")
        data[uid] = [question([v[g] for v in scores], g) for g in (0, 1)]
    return data


def panel(cfg, rows):
    trace = json.loads((TAGS / "manifest.json").read_bytes())
    original = json.loads((ROOT / "evaluation.json").read_bytes())
    if trace["input_sha256"] != sha(TAG_FILE) or trace["source_sha256"] != sha(
        Path(__file__).with_name("tag_probe.py")
    ):
        raise ValueError("Changed tag data or Qwen evaluator")
    wanted = {f"{arm}_{seed}" for arm in cfg["arms"] for seed in cfg["seeds"]}
    if set(trace["fits"]) != wanted:
        raise ValueError("Incomplete Qwen panel")
    check_fits(cfg, trace)
    n = len({(q, v) for row in rows for view in prompts(row) for q in view for v in row["values"]})
    models = {}
    for arm in cfg["arms"]:
        scores = {}
        for seed in cfg["seeds"]:
            key = f"{arm}_{seed}"
            info = trace["fits"][key]
            path = TAGS / f"{key}.jsonl"
            if info["checkpoint_sha256"] != original["fits"][key]["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint changed since the original evaluation for {key}")
            errors = info["abs_errors"]
            if len(errors) != 6 or any(not 0 <= e <= 0.003 for e in errors):
                raise ValueError(f"Reference checks failed for {key}")
            if info["sequences"] != n or info["score_sha256"] != sha(path):
                raise ValueError(f"Changed or incomplete scores for {key}")
            scores[seed] = read_scores(path, rows)
        models["qwen", arm] = scores
    roberta_tags.verify()
    for row in rows:
        if roberta_tags.prompts(row) != list(prompts(row)):
            raise ValueError("Prompt views differ between architectures")
    for head in roberta_tags.base.HEADS:
        path = roberta_tags.OUT / f"{head}.jsonl"
        models["roberta", head] = {"fixed": read_scores(path, rows)}
    return models


def aggregate(cfg, rows, runs):
    """Resample block means after averaging over all questions and matched seeds in each block."""
    blocks = [[] for _ in range(32)]
    for row in rows:
        for scores in runs.values():
            blocks[row["block"]].extend(scores[row["id"]])
    if not blocks[0] or len({len(block) for block in blocks}) != 1:
        raise ValueError("Expected 32 complete equally sized blocks")
    means = {k: fmean(r[k] for block in blocks for r in block) for k in blocks[0][0]}
    if not math.isclose(sum(means[k] for k in ("follows", "reverse", "unchanged", "tied")), 1):
        raise ValueError("Invalid switch partition")
    deltas = [fmean(r["delta"] for r in block) for block in blocks]
    low, high = interval(deltas, cfg)
    return {"questions": len(rows) * 2, "fits": len(runs), **means, "ci_low": low, "ci_high": high}


def analyze(cfg, rows, models):
    summary = {
        "n_blocks": 32,
        "unit": "question",
        "groups": GROUPS,
        "delta": "Accuracy with the correct candidate as ID minus accuracy with the distractor as ID",
        "interval": {
            "method": "paired 95% percentile bootstrap over block means, averaging seeds within block",
            "seed": cfg["bootstrap_seed"],
            "resamples": cfg["resamples"],
        },
        "ties": "Zero credit for a tied ranking. A tie with either candidate ID excludes a directional switch.",
        "sha256": {
            path.as_posix(): sha(path)
            for path in (TAG_FILE, TAGS / "manifest.json", roberta_tags.OUT / "manifest.json")
        },
        "qwen": {},
        "roberta": {},
    }
    records = []
    for (model, arm), runs in models.items():
        summary[model][arm] = {}
        for group, families in GROUPS.items():
            items = [row for row in rows if row["family"] in families]
            if len(items) != 32 * len(families):
                raise ValueError("Incomplete family group")
            levels = [(seed, {seed: data}) for seed, data in runs.items()]
            if len(runs) > 1:
                levels.append(("mean", runs))
            for seed, selections in levels:
                stats = aggregate(cfg, items, selections)
                records.append({"model": model, "arm": arm, "seed": seed, "group": group, **stats})
                if seed in ("mean", "fixed"):
                    summary[model][arm][group] = stats
    return {
        "tag_metrics.csv": csv_text(records),
        "tag_summary.json": json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
    }


def build():
    cfg, _ = settings()
    rows = list(generate_tags())
    if TAG_FILE.read_bytes() != encode(rows):
        raise ValueError("Record ID stimuli differ from generator")
    return analyze(cfg, rows, panel(cfg, rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate CSV and JSON summaries")
    args = parser.parse_args()
    files = build()
    for filename, text in files.items():
        path = REPORT / filename
        if args.write:
            path.write_bytes(text.encode())
        elif path.read_bytes() != text.encode():
            raise ValueError(f"Stale report {filename}")
    print(
        "Wrote" if args.write else "Verified",
        "the record ID analysis for nine Qwen fits and two frozen probes.",
    )


if __name__ == "__main__":
    main()
