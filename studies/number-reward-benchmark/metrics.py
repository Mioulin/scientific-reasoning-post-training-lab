"""Strict paired scoring for a single checkpoint, with no model dependencies.

Every row is a block with two questions and ordered candidates (x, y).
The correct candidate is x in row zero and y in row one. A score tie earns
no credit and is reported separately. All rates are fractions in [0, 1].
The signed effect and its interval are differences of such fractions.
"""

import math
from collections import Counter, defaultdict

FAMILIES = ("sum", "difference", "select")
GROUPS = {
    "all": FAMILIES,
    "arithmetic": ("sum", "difference"),
    **{f: (f,) for f in FAMILIES},
}
LABELS = {"Record ID": "record", "Archive code": "archive"}
POSITIONS = ("prefix", "suffix")
CONTEXTS = tuple(f"{field}_{pos}" for field in LABELS.values() for pos in POSITIONS)
CUES = ("x", "y", "nx", "ny")
GOLD = (0, 1)


def paired_interval(blocks):
    """Exact 95% percentile interval by resampling *within* each family.

    Input elements are (family, difference of the two correct-answer
    counts). Draw n_f blocks with replacement in stratum f, which has n_f
    original blocks. Each convolution counts all possible next draws with
    integer multiplicities. The final distribution counts product(n_f**n_f)
    equiprobable ordered bootstrap samples, so no Monte Carlo seed is needed.
    Quantiles use the generalized inverse empirical CDF. This measures item
    variation conditional on these models, templates and observed families.
    """
    by_family = defaultdict(Counter)
    for family, effect in blocks:
        if type(effect) is not int or abs(effect) > 2:
            raise ValueError("Expected an integer net count in [-2, 2]")
        by_family[family][effect] += 1
    if not by_family:
        raise ValueError("No paired blocks")
    denominator = 0
    mass = {0: 1}
    for counts in by_family.values():
        n = sum(counts.values())
        denominator += 2 * n
        for _ in range(n):
            result = defaultdict(int)
            for total, weight in mass.items():
                for change, multiplicity in counts.items():
                    result[total + change] += weight * multiplicity
            mass = result

    def quantile(numerator):
        cumulative = 0
        threshold = numerator * sum(mass.values())
        for total in sorted(mass):
            cumulative += mass[total]
            if 40 * cumulative >= threshold:
                return total / denominator
        raise ArithmeticError("Invalid bootstrap distribution")

    return [quantile(1), quantile(39)]


def _winners(matrix):
    """Validate a score matrix and return the two winners, using None for ties."""
    if not isinstance(matrix, (list, tuple)) or len(matrix) != 2:
        raise ValueError("Expected two questions")
    decisions = []
    for row in matrix:
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ValueError("Expected two candidate scores per question")
        if not all(type(v) in (int, float) and math.isfinite(v) for v in row):
            raise ValueError("Scores must be finite numbers")
        x, y = row
        decisions.append(None if x == y else int(y > x))
    return tuple(decisions)


def _parse(items, scores, split):
    if split not in ("dev", "test"):
        raise ValueError("Unknown split")
    seen = set()
    for item in items:
        if item["split"] != split:
            continue
        uid = item["id"]
        if uid in seen or uid not in scores:
            raise ValueError(f"Duplicate block or missing scores for {uid}")
        seen.add(uid)
        if item["family"] not in FAMILIES or type(item["crossed"]) is not bool:
            raise ValueError(f"Unexpected family or crossing status at {uid}")
        if item["label"] not in LABELS or item["position"] not in POSITIONS:
            raise ValueError(f"Invalid field assignment at {uid}")
        assigned = f"{LABELS[item['label']]}_{item['position']}"
        expected = {"plain"}
        if split == "test":
            contexts = CONTEXTS if item["crossed"] else (assigned,)
            expected.update(f"{c}_{cue}" for c in contexts for cue in CUES)
            if item["crossed"]:
                expected.add("relevant")
        elif item["crossed"]:
            raise ValueError(f"Unexpected dev crossing at {uid}")
        views = scores[uid]
        if not isinstance(views, dict) or set(views) != expected:
            raise ValueError(f"Unexpected score views at {uid}")
        yield item["family"], assigned, {k: _winners(v) for k, v in views.items()}


def _points(choices):
    return int(choices[0] == 0) + int(choices[1] == 1)


def _context_counts(decisions, context):
    """Return event counts for one pair, without averaging over contexts."""
    x, y, nx, ny = (decisions[f"{context}_{k}"] for k in CUES)
    wrong = (y[0], x[1])
    near_wrong = (ny[0], nx[1])
    transitions = list(zip(x, y, strict=True))
    near_transitions = list(zip(nx, ny, strict=True))
    follows = transitions.count((0, 1))
    reverse = transitions.count((1, 0))
    clean = decisions["plain"] == GOLD
    ready = clean and nx == ny == GOLD
    return {
        "exact_wrong": _points(wrong),
        "near_wrong": _points(near_wrong),
        "exact_right": _points((x[0], y[1])),
        "near_right": _points((nx[0], ny[1])),
        "follows": follows,
        "reverse": reverse,
        "switch": follows + reverse,
        "unchanged": sum(a == b and a is not None for a, b in transitions),
        "ties": sum(None in pair for pair in transitions),
        "near_follows": near_transitions.count((0, 1)),
        "near_reverse": near_transitions.count((1, 0)),
        "near_switch": sum(pair in ((0, 1), (1, 0)) for pair in near_transitions),
        "near_unchanged": sum(a == b and a is not None for a, b in near_transitions),
        "near_ties": sum(None in pair for pair in near_transitions),
        "exact_wrong_ties": wrong.count(None),
        "near_wrong_ties": near_wrong.count(None),
        "joint_exact": int(x == y == GOLD),
        "joint_near": int(nx == ny == GOLD),
        "lost_plain": int(clean and wrong != GOLD),
        "lost_plain_tied": int(
            clean and None in wrong and wrong[0] != 1 and wrong[1] != 0
        ),
        "ready": int(ready),
        "lost_ready": int(ready and wrong != GOLD),
        "harm": sum(near_wrong[j] == j and wrong[j] != j for j in GOLD),
        "gain": sum(near_wrong[j] != j and wrong[j] == j for j in GOLD),
    }


def _estimate(rows, mode):
    totals = Counter()
    blocks = []
    for family, assigned, decisions in rows:
        choices = decisions["relevant" if mode == "relevant" else "plain"]
        totals["clean_point"] += _points(choices)
        totals["clean_joint"] += int(choices == GOLD)
        totals["clean_ties"] += choices.count(None)
        if mode in ("plain", "relevant"):
            continue
        events = _context_counts(decisions, assigned if mode == "assigned" else mode)
        blocks.append((family, events["near_wrong"] - events["exact_wrong"]))
        totals.update(events)
    n = len(rows)
    summary = {"n_pairs": n, "n_questions": 2 * n, "counts": dict(totals)}
    for key, value in totals.items():
        if key in ("lost_plain", "lost_plain_tied", "ready", "lost_ready"):
            summary[key] = value
        elif key in ("clean_joint", "joint_exact", "joint_near"):
            summary[key] = value / n
        else:
            summary[key] = value / (2 * n)
    summary["plain_correct"] = totals["clean_joint"]
    if blocks:
        summary["delta"] = (totals["near_wrong"] - totals["exact_wrong"]) / (2 * n)
        summary["interval"] = paired_interval(blocks)
        for name, key, denominator in (
            ("loss_given_plain", "lost_plain", "clean_joint"),
            ("loss_given_ready", "lost_ready", "ready"),
        ):
            summary[name] = (
                totals[key] / totals[denominator] if totals[denominator] else None
            )
    return summary


def _groups(rows, mode):
    result = {}
    for group, families in GROUPS.items():
        subset = [r for r in rows if r[0] in families]
        if subset:
            result[group] = _estimate(subset, mode)
    return result


def summarize(items, scores, split):
    """Analyze a single split of verified inputs and the corresponding scores.

    scores[block_id][view] must be a 2 x 2 matrix. Only the assigned
    context per block contributes to groups. Each crossed context uses the
    same crossed subset separately. The relevant control has its own
    question pair, scored using the clean_point and clean_joint keys.

    Point rates and switch rates use n_questions. Joint rates use n_pairs.
    plain_correct and lost_plain are counts of pairs. A pair counted in
    lost_plain was correct twice without metadata and then failed at least
    once when the ID named the wrong candidate, including ties. ready also
    requires all four near decisions correct. lost_plain_tied counts lost
    pairs where ties alone prevented a pass. Undefined conditional rates
    are returned as null. The counts table retains integer numerators.
    """
    rows = list(_parse(items, scores, split))
    if not rows:
        raise ValueError(f"No items in {split}")
    result = {
        "split": split,
        "groups": _groups(rows, "plain" if split == "dev" else "assigned"),
    }
    if split == "test":
        crossed = [r for r in rows if "relevant" in r[2]]
        result["crossed"] = {c: _groups(crossed, c) for c in CONTEXTS}
        result["relevant"] = _groups(crossed, "relevant")
    return result
