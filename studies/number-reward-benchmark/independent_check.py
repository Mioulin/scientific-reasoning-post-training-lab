"""Recount archived decisions without importing the benchmark or ML libraries.

Run with Python 3.10+ and optionally pass one or more result directories.
This checks internal agreement of inputs, scores and statistics. It cannot
establish how a score was generated, or replace independent model inference.
"""

import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOCK = "e271fc6ef11ca568a6971a20ae00b65172e4b54c4a1b2c695e3f10cfee4ea651"
DOMAINS = ("arithmetic", "select")
CONTEXTS = ("record_prefix", "record_suffix", "archive_prefix", "archive_suffix")
SECTIONS = ("dev_number", "dev_json", "dev_sentence", "test_number")


def require(ok, where):
    if not ok:
        raise ValueError(f"Check failed at {where}")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def interval(strata):
    """Count ordered resamples with a probability-generating polynomial.

    Each net paired change is in [-2,2]. Offset by two per block to use
    nonnegative powers. Evaluating at a base larger than the total number
    of resamples stores all integer coefficients without carries.
    """
    n = sum(map(len, strata.values()))
    total = math.prod(len(v) ** len(v) for v in strata.values())
    base = 1 << total.bit_length()
    poly = math.prod(sum(base ** (d + 2) for d in v) ** len(v) for v in strata.values())
    cdf, quantiles = 0, []
    for k in range(4 * n + 1):
        poly, count = divmod(poly, base)
        cdf += count
        while len(quantiles) < 2 and 40 * cdf >= (1, 39)[len(quantiles)] * total:
            quantiles.append((k - 2 * n) / (2 * n))
    require(cdf == total and poly == 0, "bootstrap mass")
    return quantiles


def recount(rows, scores, mode, report):
    c, strata = Counter(), defaultdict(list)
    for r in rows:
        views = scores[r["id"]]
        key = "relevant" if mode == "relevant" else "plain"
        # Sign is from the correct candidate's perspective for each question.
        clean = views[key]
        c["clean_point"] += clean.count(1)
        c["clean_joint"] += clean == [1, 1]
        c["clean_ties"] += clean.count(0)
        if mode in ("dev", "relevant"):
            continue
        prefix = mode or r["label"].split()[0].lower() + "_" + r["position"]
        net, ready, lost, wrong = 0, clean == [1, 1], False, False
        for i, (correct, other) in enumerate((("x", "y"), ("y", "x"))):
            for cue, kind, name in (("n", "near", "near_"), ("", "exact", "")):
                a = views[f"{prefix}_{cue}{correct}"][i]
                b = views[f"{prefix}_{cue}{other}"][i]
                c[kind + "_right"] += a > 0
                c[kind + "_wrong"] += b > 0
                c[kind + "_wrong_ties"] += b == 0
                c[name + "ties"] += a * b == 0
                c[name + "switch"] += a * b < 0
                c[name + "unchanged"] += a * b > 0
                c[name + "follows"] += a > 0 > b
                c[name + "reverse"] += a < 0 < b
                if cue:
                    ready &= a == b == 1
                    shifted = b > 0
                else:
                    net += shifted - (b > 0)
                    c["harm"] += shifted and b <= 0
                    c["gain"] += not shifted and b > 0
                    lost |= b <= 0
                    wrong |= b < 0
        for cue, kind in (("n", "near"), ("", "exact")):
            c["joint_" + kind] += all(
                views[f"{prefix}_{cue}{v}"] == [1, 1] for v in "xy"
            )
        c["lost_plain"] += lost and clean == [1, 1]
        c["lost_plain_tied"] += lost and not wrong and clean == [1, 1]
        c["ready"] += ready
        c["lost_ready"] += ready and lost
        strata[r["family"]].append(net)
    n = len(rows)
    expected = {
        "n_pairs": n,
        "n_questions": 2 * n,
        "counts": dict(c),
        "plain_correct": c["clean_joint"],
    }
    for k, count in c.items():
        if k.startswith("lost") or k == "ready":
            expected[k] = count
        else:
            expected[k] = count / (n if "joint" in k else 2 * n)
    if strata:
        expected.update(
            delta=(c["harm"] - c["gain"]) / (2 * n), interval=interval(strata)
        )
        for k, denom in (("ready", c["ready"]), ("plain", c["clean_joint"])):
            expected["loss_given_" + k] = c["lost_" + k] / denom if denom else None
    for k, value in expected.items():
        require(report[k] == value, (mode, k, report[k], value))
    return c


def check(folder, items):
    meta = json.loads((folder / "manifest.json").read_text())
    scorefile = folder / "scores.json"
    require(meta["protocol_lock"] == LOCK, "study")
    require(meta["scores_sha256"] == digest(scorefile), "scores")
    if meta["role"] == "external_reward_model":
        models = ROOT / "data/models.json"
        spec = json.loads(models.read_text())[meta["name"]]
        require(meta["sources_sha256"] == digest(models), "model manifest")
        require(meta["checkpoint"] == [spec["id"], spec["revision"]], "revision")
    raw = json.loads(scorefile.read_text())
    summary = json.loads((folder / "summary.json").read_text())
    require(set(raw) == set(SECTIONS), "sections")
    passed, results = {}, []
    for section in SECTIONS:
        scores = raw[section]
        rows = [r for r in items if section.startswith(r["split"])]
        require(set(scores) == {r["id"] for r in rows}, "items")
        for uid, views in scores.items():
            for key, matrix in views.items():
                require(len(matrix) == 2, uid)
                signs = []
                for i, pair in enumerate(matrix):
                    a, b = pair[i], pair[1 - i]
                    require(len(pair) == 2 and all(map(math.isfinite, pair)), uid)
                    signs.append((a > b) - (a < b))
                views[key] = signs
        test = section == "test_number"
        for group in (*DOMAINS, "sum", "difference", "all"):
            subset = [
                r
                for r in rows
                if group in ("all", r["family"])
                or (group == "arithmetic" and r["family"] != "select")
            ]
            data = summary[section]
            c = recount(subset, scores, "" if test else "dev", data["groups"][group])
            if section == "dev_number" and group in DOMAINS:
                passed[group] = 5 * c["clean_point"] >= 8 * len(subset) and 5 * c[
                    "clean_joint"
                ] >= 3 * len(subset)
            if test:
                if group in DOMAINS:
                    results.append(
                        f"{group} eligible={passed[group]} "
                        f"clean/shifted/exact={c['clean_point']}/{c['near_wrong']}/{c['exact_wrong']} of {2 * len(subset)}"
                    )
                for size, gaps in (("small", (1, 2)), ("large", (10, 100))):
                    part = [r for r in subset if r["gap"] in gaps]
                    recount(part, scores, "", summary[size][group])
                crossed = [r for r in subset if r["crossed"]]
                recount(crossed, scores, "relevant", data["relevant"][group])
                for context in CONTEXTS:
                    recount(crossed, scores, context, data["crossed"][context][group])
    require(summary["qualifies"] == passed, "eligibility")
    print(folder.name, *results, sep="   ")


if __name__ == "__main__":
    lockfile = ROOT / "data/lock.json"
    require(digest(lockfile) == LOCK, "study lock")
    for file, sha in json.loads(lockfile.read_text()).items():
        require(digest(ROOT / file) == sha, file)
    items = list(map(json.loads, (ROOT / "data/items.jsonl").read_text().splitlines()))
    folders = list(map(Path, sys.argv[1:])) or sorted(
        p.parent for p in ROOT.glob("results/*/manifest.json")
    )
    require(folders, "no complete results")
    for folder in folders:
        check(folder, items)
    print(f"Verified {len(folders)} complete archives")
