"""Post hoc preference fit and random-initialization controls. No optimization.

With --run, score all training menus at initialization and after fitting, and score
the shared compact test menu once per initialization. The default command checks
the archived scores and CSV without importing PyTorch or accessing checkpoints.
"""

import argparse
import csv
import io
import json
import math
from pathlib import Path

from .pair_design import CONFIG, ROOT, RUN, menu, preferences, save, settings, sha
from .pairs import FAMILIES, encode
from .pairs_verify import verify

RAW = ROOT / "fit_probe"
REPORT = Path("reports/pairs/fit_probe.csv")
MAIN = ("rate", "difference", "mean")


def menus(cfg, items):
    """For analysis only, put the correct answer first in each comparison."""
    train = [r for r in items if r["split"] == "train"]
    result = {}
    for arm in cfg["arms"]:
        cases = iter(preferences(items, arm))
        result[arm] = [(r, [next(cases), next(cases)]) for r in train]
        if next(cases, None) is not None:
            raise ValueError("Unexpected extra training comparison")
    result["compact"] = []
    for r in items:
        if r["split"] == "test":
            ordered = [(q, (a, b)[i], (a, b)[1 - i]) for q, a, b, i in menu(r, "compact")]
            result["compact"].append((r, ordered))
    for name, pairs in result.items():
        if len(pairs) != (384 if name == "compact" else 192):
            raise ValueError("Unexpected menu size")
        for row, comparisons in pairs:
            for (q, good, bad), prompt, v in zip(comparisons, row["questions"], row["values"], strict=True):
                if q != prompt or json.loads(good)["answer"] != v or good == bad:
                    raise ValueError("Mismatched prompts or targets")
    return result


def sequences(groups):
    """Deduplicate independent chats, never concatenate candidates into one prompt."""
    return list(
        dict.fromkeys((q, a) for pairs in groups for _, cs in pairs for q, g, b in cs for a in (g, b))
    )


def jobs(cfg, groups):
    for seed in cfg["seeds"]:
        yield f"initial_{seed}", seed, None, sequences(groups.values())
        for arm in cfg["arms"]:
            yield f"{arm}_{seed}", seed, arm, sequences([groups[arm]])


def labels(items, strings):
    loc = {q: (r["id"], i) for r in items for i, q in enumerate(r["questions"])}
    return [(loc[q][0], loc[q][1], json.loads(a)["answer"]) for q, a in strings]


def run(cfg, items, groups, cache, device):
    import torch

    from .pair_eval import full_check, panel
    from .pair_model import Prefix, RewardTail, fingerprint

    pre = Prefix(cache, cfg, device)
    fits = {(seed, arm): (path, state) for seed, arm, path, state in panel(cfg, pre)}
    info = pre.build(sequences(groups.values()), RewardTail(pre.model, cfg, 0, device))
    print(info, flush=True)
    trace = {"provenance": pre.provenance, "prefix": info, "code_sha256": sha(__file__), "runs": {}}
    RAW.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for key, seed, arm, strings in jobs(cfg, groups):
            tail = RewardTail(pre.model, cfg, seed, device).eval()
            if arm is None:
                expected = fits[seed, cfg["arms"][0]][1]["init"]
            else:
                checkpoint, state = fits[seed, arm]
                tail.restore(checkpoint)
                expected = state["final"]
            digest = fingerprint(tail.adapters())
            if digest != expected:
                raise ValueError(f"Parameter fingerprint mismatch for {key}")
            indices = [pre.index[s] for s in strings]
            scores = []
            for start in range(0, len(indices), 32):
                scores.extend(tail(*pre.batch(indices[start : start + 32])).tolist())
            if not all(map(math.isfinite, scores)):
                raise ValueError("Nonfinite scalar reward")
            errors = full_check(pre, tail, strings, scores)
            # Each raw line identifies a stimulus, question index and numeric answer.
            payload = encode(
                {"id": uid, "question": j, "answer": v, "score": value}
                for (uid, j, v), value in zip(labels(items, strings), scores, strict=True)
            )
            path = RAW / f"{key}.jsonl"
            if path.exists() and path.read_bytes() != payload:
                raise FileExistsError(f"Different archived scores in {path}")
            path.write_bytes(payload)
            trace["runs"][key] = {
                "fingerprint": digest,
                "scores_sha256": sha(path),
                "abs_errors": errors,
                "sequences": len(scores),
            }
            print(key, len(scores), "scores, max absolute error", max(errors), flush=True)
            del tail
    save(RAW / "manifest.json", trace)


def summarize(pairs, scores):
    """Strictly positive margins count. Ties fail their comparison and the pair."""
    correct = joint = ties = 0
    for _, comparisons in pairs:
        margins = [scores[q, good] - scores[q, bad] for q, good, bad in comparisons]
        if len(margins) != 2 or not all(map(math.isfinite, margins)):
            raise ValueError("Expected two finite margins")
        correct += sum(m > 0 for m in margins)
        joint += all(m > 0 for m in margins)
        ties += sum(m == 0 for m in margins)
    n = len(pairs)
    return {
        "pairs": n,
        "comparisons": 2 * n,
        "correct": correct,
        "point": correct / (2 * n),
        "joint_correct": joint,
        "joint": joint / n,
        "tied_comparisons": ties,
    }


def table(name, seed, stage, pairs, scores):
    test = name == "compact"
    subsets = {"all": pairs, "arithmetic": [p for p in pairs if p[0]["family"] in MAIN]}
    for family in FAMILIES if test else ("lookup",):
        subsets[family] = [p for p in pairs if p[0]["family"] == family]
    for group, subset in subsets.items():
        yield {
            "split": "test" if test else "train",
            "menu": name,
            "seed": seed,
            "stage": stage,
            "group": group,
            **summarize(subset, scores),
        }


def read_scores(path, info, items, strings):
    if info["scores_sha256"] != sha(path) or info["sequences"] != len(strings):
        raise ValueError("Score file changed or incomplete")
    if len(info["abs_errors"]) != 6 or not all(0 <= e <= 0.003 for e in info["abs_errors"]):
        raise ValueError("Native score check failed")
    scores = {}
    lines = path.read_text().splitlines()
    for line, key, expected in zip(lines, strings, labels(items, strings), strict=True):
        r = json.loads(line)
        score = r["score"]
        if (r["id"], r["question"], r["answer"]) != expected:
            raise ValueError("Mismatched score identity")
        if type(score) not in (float, int) or not math.isfinite(score):
            raise ValueError("Nonfinite or invalid score")
        scores[key] = score
    return scores


def derive(cfg, items, groups):
    trace = json.loads((RAW / "manifest.json").read_text())
    p = trace["provenance"]
    if p["config_sha256"] != sha(CONFIG) or p["data_sha256"] != cfg["items_sha256"]:
        raise ValueError("Configuration or data mismatch")
    if trace["code_sha256"] != sha(__file__) or any(
        sha(Path(__file__).with_name(k)) != v for k, v in p["source"].items()
    ):
        raise ValueError("Source files changed since measurement")
    prefix = trace["prefix"]
    if prefix["sequences"] != len(sequences(groups.values())) or not 0 <= prefix["max_abs_error"] <= 0.003:
        raise ValueError("Invalid prefix provenance")
    if set(trace["runs"]) != {job[0] for job in jobs(cfg, groups)}:
        raise ValueError("Unexpected model panel")
    rows = []
    for key, seed, arm, strings in jobs(cfg, groups):
        info = trace["runs"][key]
        if arm is not None:
            fit = json.loads((RUN / f"{key}.json").read_text())
            if (fit["seed"], fit["arm"], fit["provenance"]) != (seed, arm, p):
                raise ValueError("Training run mismatch")
            if (
                fit["final"] != info["fingerprint"]
                or fit["init"] != trace["runs"][f"initial_{seed}"]["fingerprint"]
            ):
                raise ValueError("Mismatched initial or final parameter fingerprint")
        scores = read_scores(RAW / f"{key}.jsonl", info, items, strings)
        for name in groups if arm is None else (arm,):
            stage = "initial" if arm is None else "final"
            rows.extend(table(name, seed, stage, groups[name], scores))
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Measure locally using the original fitted panel")
    parser.add_argument("--cache", default=".cache/huggingface")
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="mps")
    args = parser.parse_args()
    cfg, items = settings()
    verify(items)
    groups = menus(cfg, items)
    if args.run:
        run(cfg, items, groups, args.cache, args.device)
    text = derive(cfg, items, groups)
    if args.run:
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(text)
    if REPORT.read_bytes() != text.encode():
        raise ValueError("Stale fit probe table")
    print("Verified", REPORT)


if __name__ == "__main__":
    main()
