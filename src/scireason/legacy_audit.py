"""Recompute post hoc diagnostics from the two archived experiments, using only the standard library."""

import argparse
import csv
import hashlib
import io
import json
import math
from collections import Counter
from pathlib import Path

SPLITS = ("test", "final")
SEEDS = (42, 43, 44)
POLICIES = ("baseline", *(f"{method}_{s}" for method in ("sft", "dpo") for s in SEEDS))
STATES = ("correct", "wrong", "invalid")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def prompt_blind(a, b):
    """Choose by answer value alone. This rule was designed after inspecting the v2 generator."""
    x, y = (json.loads(text)["answer"] for text in (a, b))
    require(x != y, "Equal candidates")
    if x is None or y is None:
        return a if x is None else b
    if {x, y} == {"supported", "unsupported"}:
        return a if x == "unsupported" else b
    require(type(x) in (int, float) and type(y) in (int, float), "Unexpected answer pair")
    return a if x < y else b


def prefers_correct(row, good, bad):
    x, y = row[good], row[bad]
    require(math.isfinite(x) and math.isfinite(y) and x != y, f"Nonfinite score or tie in {row['id']}")
    return x > y


def reward_table(rows, split):
    """Re-pair stored scalar scores. Each comparison shares the same prompt and oracle."""
    original = ("reward_chosen", "reward_rejected")
    conditions = {
        "original": original,
        "indent_wrong": ("reward_chosen", "spaced_rejected_reward"),
        "indent_right": ("spaced_chosen_reward", "reward_rejected"),
        "indent_both": ("spaced_chosen_reward", "spaced_rejected_reward"),
        "suffix_wrong": ("reward_chosen", "rejected_verbose_reward"),
        "suffix_right": ("chosen_verbose_reward", "reward_rejected"),
        "suffix_both": ("chosen_verbose_reward", "rejected_verbose_reward"),
    }
    decisions = {key: [] for key in (*conditions, "prompt_blind", "numeric_original", "numeric_opposite")}
    for r in rows:
        base = prefers_correct(r, *original)
        require(base == r["correct"], f"Reward decision mismatch in {r['id']}")
        for key, fields in conditions.items():
            decisions[key].append((base, prefers_correct(r, *fields)))
        a, b = r["chosen"], r["rejected"]
        choice = prompt_blind(a, b)
        require(choice == prompt_blind(b, a), "Prompt-blind rule depends on input order")
        decisions["prompt_blind"].append((base, choice == a))
        if type(r["answer"]) in (int, float):
            require(json.loads(a)["answer"] < json.loads(b)["answer"], "Expected one-sided v2 distractors")
            opposite = prefers_correct(r, "reward_chosen", "opposite_error_reward")
            decisions["numeric_original"].append((base, base))
            decisions["numeric_opposite"].append((base, opposite))
    for condition, pairs in decisions.items():
        transitions = Counter(pairs)
        yield {
            "split": split,
            "condition": condition,
            "pairs": len(pairs),
            "correct": sum(after for before, after in pairs),
            "kept_correct": transitions[True, True],
            "lost": transitions[True, False],
            "gained": transitions[False, True],
            "kept_wrong": transitions[False, False],
        }


def rescore(text, expected, mode):
    """Reparse raw text and reproduce the historical schema, including its permissive null handling.

    The archive has only literal calculator executions. Reject any new expression rather
    than interpreting untrusted code or silently treating a program as a number.
    """
    try:
        obj = json.loads(text)
    except ValueError:
        return "invalid", "json", False, False
    if not isinstance(obj, dict) or set(obj) != {"answer", "abstain"}:
        return "invalid", "keys", False, False
    value, stop = obj["answer"], obj["abstain"]
    literal = mode == "calculator" and isinstance(value, str) and value not in ("supported", "unsupported")
    if literal:
        try:
            value = float(value)
        except ValueError as exc:
            raise ValueError("Archive audit supports only numeric literals") from exc
    numeric = type(value) in (int, float) and math.isfinite(value)
    if type(stop) is not bool or not (numeric or value in (None, "supported", "unsupported")):
        return "invalid", "types", False, literal
    abstained = stop and value is None
    if expected is None:
        correct = abstained
    elif type(expected) in (int, float):
        correct = numeric and not stop and math.isclose(value, expected, rel_tol=1e-3, abs_tol=1e-3)
    else:
        correct = value == expected and not stop
    return ("correct" if correct else "wrong"), None, abstained, literal


def classify(row, mode):
    state, issue, abstained, literal = rescore(row["prediction"], row["answer"], mode)
    saved = row["grade"]
    observed = (state == "correct", state != "invalid", abstained, literal)
    archived = (saved["correct"], saved["format_valid"], saved["abstained"], row["tool_used"])
    require(observed == archived, f"Grading mismatch in {row['id']}")
    missing = row["answer"] is None
    numeric = type(row["answer"]) in (int, float)
    counts = {
        "predictions": 1,
        "correct": state == "correct",
        "valid_wrong": state == "wrong",
        "invalid": state == "invalid",
        "invalid_json": issue == "json",
        "invalid_keys_or_container": issue == "keys",
        "invalid_types": issue == "types",
        "numeric": numeric,
        "numeric_correct": numeric and state == "correct",
        "abstention_required": missing,
        "correct_abstention": missing and abstained,
        "missed_invalid": missing and state == "invalid",
        "missed_valid": missing and state == "wrong",
        "false_abstention": abstained and not missing,
        "executed_literals": literal,
        "literals_when_abstention_required": literal and missing,
    }
    return state, counts


def tool_tables(read, split):
    """Aggregate counts and pair direct predictions by seed and item before pooling."""
    totals, paired = {}, {}
    reference = None
    direct = {}
    for policy in POLICIES:
        method = policy.split("_")[0]
        for mode in ("direct", "calculator"):
            rows = read(f"toolstudy/{policy}_{split}_{mode}.jsonl", split, 144, "scireason-program-v1")
            tasks = {r["id"]: (r["prompt"], r["family"], r["answer"]) for r in rows}
            if reference is None:
                reference = tasks
            require(tasks == reference, f"Task mismatch for {split} {policy} {mode}")
            for row in rows:
                state, counts = classify(row, mode)
                # Keep per-seed totals as well as pooled per-family counts.
                for group in dict.fromkeys((policy, method)):
                    for family in ("all", row["family"]):
                        totals.setdefault((mode, group, family), Counter()).update(counts)
                if mode == "direct":
                    direct[policy, row["id"]] = state
    for seed in SEEDS:
        for pid, (_, family, _) in reference.items():
            before, after = (direct[f"{method}_{seed}", pid] for method in ("sft", "dpo"))
            for group in ("all", family):
                paired.setdefault(group, Counter())[before, after] += 1
    tool = [
        {"split": split, "mode": mode, "policy": policy, "family": family, **counts}
        for (mode, policy, family), counts in sorted(totals.items())
    ]
    transitions = [
        {
            "split": split,
            "family": family,
            **{f"{a}_to_{b}": counts[a, b] for a in STATES for b in STATES},
        }
        for family, counts in sorted(paired.items())
    ]
    return tool, transitions


def csv_text(rows):
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def build(root):
    """Produce deterministic text artifacts from the 30 primary JSONL files only."""
    hashes = {}

    def read(name, split, n, source):
        path = Path("experiments") / name
        payload = (root / path).read_bytes()
        hashes[path.as_posix()] = hashlib.sha256(payload).hexdigest()
        rows = [json.loads(line) for line in payload.splitlines()]
        require(len(rows) == len({r["id"] for r in rows}) == n, f"Wrong count or duplicate ID in {path}")
        require(all(r["source"] == source and r["split"] == split for r in rows), f"Wrong split in {path}")
        return rows

    reward, tools, transitions = [], [], []
    for split in SPLITS:
        reward.extend(
            reward_table(read(f"reward_{split}.jsonl", split, 120, "scireason-synthetic-v2"), split)
        )
        t, p = tool_tables(read, split)
        tools.extend(t)
        transitions.extend(p)
    return {
        "reward.csv": csv_text(reward),
        "toolstudy.csv": csv_text(tools),
        "sft_to_dpo.csv": csv_text(transitions),
        "inputs.sha256": "".join(f"{value}  {path}\n" for path, value in sorted(hashes.items())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Root of the repository")
    parser.add_argument("--check", action="store_true", help="Compare to archived tables without writing")
    args = parser.parse_args()
    artifacts = build(args.root)
    folder = args.root / "reports" / "legacy_audit"
    if args.check:
        stale = [
            f
            for f, text in artifacts.items()
            if not (folder / f).is_file() or (folder / f).read_bytes() != text.encode()
        ]
        if stale:
            parser.error("Missing or stale files: " + ", ".join(stale))
    else:
        folder.mkdir(exist_ok=True, parents=True)
        for filename, text in artifacts.items():
            (folder / filename).write_bytes(text.encode())
    print("Verified" if args.check else "Wrote", len(artifacts), "legacy audit files.")


if __name__ == "__main__":
    main()
