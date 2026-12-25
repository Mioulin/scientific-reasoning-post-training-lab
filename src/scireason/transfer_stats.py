"""Check the transfer panel and estimate the paired collision-minus-shuffled switch contrast."""

import argparse
import json
import math
from statistics import fmean

from .pair_design import ROOT, settings, sha
from .pair_stats import REPORT, csv_text, interval
from .pairs import FAMILIES, encode
from .tag_stats import winner
from .transfer_items import FILE, generate_transfer, verify_transfer, views

ARMS = ("shuffled", "collision", "mirrored")
SCORES = ROOT / "transfer" / "scores"
GROUPS = {"arithmetic": ("rate", "difference", "mean", "sum"), **{f: (f,) for f in FAMILIES}}
CONTEXTS = ("plain", "prefix", "suffix")
TAG_FIELDS = (
    "point_x",
    "point_y",
    "joint_x",
    "joint_y",
    "matching_gold",
    "matching_distractor",
    "id_effect",
    "switch",
    "follows",
    "reverse",
    "unchanged",
    "tied",
)


def item_metrics(choices):
    """One pair, with either no tag or the two tag values in ascending order.

    Each tuple holds the choices for q0 and q1 *under the same ID*. Both questions
    must be correct within a tuple to count as a joint success. In contrast,
    switching is measured across tuples within a single question.
    """
    if len(choices) not in (1, 2) or any(len(c) != 2 for c in choices):
        raise ValueError("Expected one plain view or two ID views with two questions each")
    points = [(int(a == 0) + int(b == 1)) / 2 for a, b in choices]
    joint = [int(a == 0 and b == 1) for a, b in choices]
    out = {
        "point": fmean(points),
        "joint": fmean(joint),
        "point_ties": fmean(v is None for pair in choices for v in pair),
        "joint_ties": fmean(None in pair for pair in choices),
        **dict.fromkeys(TAG_FIELDS),
    }
    if len(choices) == 1:
        return out

    x, y = choices
    right = (int(x[0] == 0) + int(y[1] == 1)) / 2
    wrong = (int(y[0] == 0) + int(x[1] == 1)) / 2
    switches = list(zip(x, y, strict=True))
    follows = switches.count((0, 1)) / 2
    reverse = switches.count((1, 0)) / 2
    out.update(
        point_x=points[0],
        point_y=points[1],
        joint_x=joint[0],
        joint_y=joint[1],
        matching_gold=right,
        matching_distractor=wrong,
        id_effect=right - wrong,
        switch=follows + reverse,
        follows=follows,
        reverse=reverse,
        unchanged=fmean(a == b and a is not None for a, b in switches),
        tied=fmean(None in pair for pair in switches),
    )
    if out["switch"] + out["unchanged"] + out["tied"] != 1 or out["point"] != (right + wrong) / 2:
        raise ValueError("Inconsistent point or switch counts")
    if not out["tied"] and out["id_effect"] != follows - reverse:
        raise ValueError("Sign convention mismatch")
    return out


def read_scores(path, rows):
    output, seen = {}, {}
    for item, line in zip(rows, path.read_bytes().splitlines(), strict=True):
        record = json.loads(line)
        uid = item["id"]
        if set(record) != {"id", "scores"} or uid != record["id"] or uid in output:
            raise ValueError(f"Unexpected or duplicate transfer row in {path}")
        scores = record["scores"]
        if not isinstance(scores, list) or len(scores) != 5:
            raise ValueError("Expected five views")
        choices = []
        for pair, questions in zip(scores, views(item), strict=True):
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError("Expected a pair of questions")
            choices.append(tuple(winner(v) for v in pair))
            for question, values in zip(questions, pair, strict=True):
                if seen.setdefault(question, values) != values:
                    raise ValueError("Same question received different scores")
        output[uid] = {
            "plain": item_metrics(choices[:1]),
            "prefix": item_metrics(choices[1:3]),
            "suffix": item_metrics(choices[3:]),
        }
    return output


def block_estimates(rows, runs, context):
    """Within each block give equal weight to all families, both questions and every seed."""
    blocks = [[] for _ in range(32)]
    for item in rows:
        blocks[item["block"]].extend(run[item["id"]][context] for run in runs)
    if not blocks[0] or len({len(b) for b in blocks}) != 1:
        raise ValueError("Expected 32 complete transfer blocks")
    means = {
        k: None if v is None else fmean(item[k] for block in blocks for item in block)
        for k, v in blocks[0][0].items()
    }
    if context == "plain":
        return means, None
    return means, [fmean(item["switch"] for item in block) for block in blocks]


def contrast(cfg, collision, shuffled):
    """Subtract within each block and matched seed before resampling the 32 differences."""
    seeds = cfg["seeds"]
    diffs = {s: [a - b for a, b in zip(collision[s], shuffled[s], strict=True)] for s in seeds}
    if any(len(d) != 32 for d in diffs.values()):
        raise ValueError("Incomplete matched comparison")
    delta = [fmean(diffs[s][i] for s in seeds) for i in range(32)]
    return {
        "delta": fmean(delta),
        "by_seed": {str(s): fmean(diffs[s]) for s in seeds},
        "interval": interval(delta, cfg),
    }


def analyze(cfg, rows, panel):
    summary = {
        "unit": "question for switches and point accuracy, two questions under the same ID for joint accuracy",
        "tagged_average": "Equal weight to the two ID values. Each tie receives zero correctness credit.",
        "switch": "A strict change in either direction. Any tied endpoint is reported separately.",
        "contrast": "Collision minus shuffled switch rate. Mirrored is a descriptive reference.",
        "bootstrap": {
            "blocks": 32,
            "seed": cfg["bootstrap_seed"],
            "resamples": cfg["resamples"],
            "method": "95% paired percentile interval with seeds averaged within blocks",
        },
        "groups": GROUPS,
        "input_sha256": sha(FILE),
        "arms": {arm: {} for arm in ARMS},
        "switch_contrasts": {},
    }
    records = []
    for group, families in GROUPS.items():
        items = [r for r in rows if r["family"] in families]
        if len(items) != len(families) * 32:
            raise ValueError("Missing transfer items")
        blocks = {k: {arm: {} for arm in ARMS} for k in ("prefix", "suffix")}
        for arm in ARMS:
            out = summary["arms"][arm][group] = {}
            for seed in [*cfg["seeds"], "mean"]:
                seeds = cfg["seeds"] if seed == "mean" else [seed]
                runs = [panel[arm, s] for s in seeds]
                for context in CONTEXTS:
                    metrics, switches = block_estimates(items, runs, context)
                    if seed != "mean" and switches is not None:
                        blocks[context][arm][seed] = switches
                    if seed == "mean":
                        out[context] = metrics
                    records.append(
                        {
                            "arm": arm,
                            "seed": seed,
                            "group": group,
                            "context": context,
                            "questions": 2 * len(items),
                            "pairs": len(items),
                            **metrics,
                        }
                    )
        summary["switch_contrasts"][group] = {}
        for context, values in blocks.items():
            diff = contrast(cfg, values["collision"], values["shuffled"])
            observed = [summary["arms"][a][group][context]["switch"] for a in ("collision", "shuffled")]
            if not math.isclose(diff["delta"], observed[0] - observed[1], abs_tol=1e-12):
                raise ValueError("Block means disagree with pooled switch rates")
            summary["switch_contrasts"][group][context] = diff
    summary["primary"] = {
        "group": "arithmetic",
        "context": "suffix",
        "questions": 256,
        **summary["switch_contrasts"]["arithmetic"]["suffix"],
    }
    return {
        "transfer_metrics.csv": csv_text(records),
        "transfer_summary.json": json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n",
    }


def build():
    from .transfer_study import verify_manifest

    verify_manifest()
    cfg, _ = settings()
    rows = list(generate_transfer())
    if FILE.read_bytes() != encode(rows):
        raise ValueError("Transfer file differs from the recorded generator")
    verify_transfer(rows)
    panel = {
        (arm, seed): read_scores(SCORES / f"{arm}_{seed}.jsonl", rows)
        for arm in ARMS
        for seed in cfg["seeds"]
    }
    return analyze(cfg, rows, panel)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="Rebuild summaries from verified archived scores"
    )
    args = parser.parse_args()
    files = build()
    for name, text in files.items():
        path = REPORT / name
        if args.write:
            path.write_bytes(text.encode())
        elif path.read_bytes() != text.encode():
            raise ValueError(f"Changed transfer report {name}")
    print(json.loads(files["transfer_summary.json"])["primary"])


if __name__ == "__main__":
    main()
