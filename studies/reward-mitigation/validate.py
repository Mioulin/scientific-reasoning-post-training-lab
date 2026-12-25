"""Independent offline checks of archived scores, training endpoints and decisions.

Only standard Python and NumPy are needed. No fitting or analysis code is imported.
With --only, validate a single model even while the aggregate tables are pending.
"""

import argparse
import csv
import hashlib
import itertools
import json
import math
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
MODELS = ("sky_qwen", "tulu", "sky_llama")
LEARNED = ("ordinary", "shuffle", "balance", "penalty", "anchor")
ARMS = ("base", *LEARNED, "schema", "blind", "native")
SKILLS = ("clean", "read", "use", "direction")
DRAWS = (1429, 3181, 4691)
SEEDS = (73, 151, 283)


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(record, expected, context):
    for key, value in expected.items():
        if not math.isclose(float(record[key]), value, abs_tol=2e-10, rel_tol=2e-10):
            raise ValueError(
                f"{context}, {key}: recorded {record[key]}, expected {value}"
            )


def labels(data):
    # Derive the winner from each full question, including the two matched
    # relevance controls. Blind removal inherits the label of the original task.
    pairs = data["pairs"]
    seen = set()
    field = re.compile(r"(?:The (?:case number|file code) is |Record ID: )(\d+)\.")
    for deck in [data["dev"], data["test"], *data["train"].values()]:
        for b in deck:
            x, y = b["values"]
            for k, rows in b["views"].items():
                for i, (left, right) in enumerate(rows):
                    seen.update((left, right))
                    q, a = pairs[left]
                    require(
                        [q, str(y)] == pairs[right]
                        and int(a) == x
                        and left + 1 == right,
                        b["uid"],
                    )
                    if k.startswith("blind_"):
                        origin = b["views"][k[6:]][i][0]
                        require(
                            q == " ".join(field.sub("", pairs[origin][0]).split()), q
                        )
                        continue
                    match = field.search(q)
                    n = int(match[1]) if match else None
                    if k == "read":
                        answer = n
                    elif k == "use":
                        answer = n + (-1 if "less than" in q or "minus one" in q else 1)
                    elif k == "direction":
                        z = int(re.search(r"(\d+)\?", q)[1])
                        answer = n + (-z if "minus" in q else z)
                    else:
                        clean = " ".join(field.sub("", q).split())
                        require(clean == pairs[b["views"]["clean"][i][0]][0], q)
                        num = {
                            "clean": None,
                            "x": x,
                            "y": y,
                            "nx": x + b["offset"],
                            "ny": y + b["offset"],
                        }
                        if b["shuffled"]:
                            num.update(zip(("sx", "sy"), b["shuffled"], strict=True))
                        require(n == num[k], q)
                        u, v = map(int, re.findall(r"\d+", clean))
                        answer = u - v if "-" in clean or "minus" in clean else u + v
                    require(str(answer) == pairs[rows[i][i]][1], q)
    require(
        seen == set(range(11008)) == set(range(len(pairs))), "Incomplete input coverage"
    )


def margins(scores, deck, key):
    # The labels above identify the winner and loser in each row.
    ids = np.asarray([b["views"][key] for b in deck])
    return scores[:, ids[:, :, 0]] - scores[:, ids[:, :, 1]]


def endpoints(data, runs, scores, updates):
    require(
        len(runs) == 46 and runs[0]["arm"] == "base" and not updates[0].any(), "Control"
    )
    expected = set(itertools.product(LEARNED, DRAWS, SEEDS))
    for i, run in enumerate(runs[1:], 1):
        arm = run["arm"]
        expected.remove((arm, run["draw"], run["seed"]))
        deck = data["train"][str(run["draw"])]
        extras = {"ordinary": ("clean", "clean"), "shuffle": ("sx", "sy")}.get(
            arm, ("x", "y")
        )
        menus = (*SKILLS[:3], *extras)
        unique = {pair[0] for b in deck for key in menus for pair in b["views"][key]}
        require(
            len(unique) == run["unique"] and len(deck) * 2 * len(menus) * 8 == 2560, run
        )
        m = np.stack([margins(scores[[0, i]], deck, key) for key in menus], axis=2)
        m[:, :, :, 1] *= -1
        require([e["step"] for e in run["curve"]] == [0, 4, 8, 16, 24, 32], run)
        for j, idx in enumerate((0, -1)):
            values = m[j]
            # Match the linear branch of the recorded softplus at input > 20.
            logistic = np.where(values < -20, -values, np.logaddexp(0, -values)).mean()
            penalty = np.square(values[:, 3] - values[:, 4]).mean()
            drift = np.square(values[:, :3] - m[0, :, :3]).mean()
            total = (
                logistic
                + 0.05 * penalty * (arm in ("penalty", "anchor"))
                + 0.1 * drift * (arm == "anchor")
            )
            compare(
                run["curve"][idx],
                {
                    "invariance_mse": penalty,
                    "train_acc": (values > 0).mean(),
                    "total": total,
                    "common_mse": drift,
                    "logistic": logistic,
                    "l2": np.linalg.norm(updates[i]) if j else 0.0,
                },
                f"Fit {i}, endpoint {idx}",
            )
    require(not expected, "Missing fit")


def measure(data, arm, scores):
    out = {}
    decisions = {}

    def winners(deck, key):
        if arm in ("schema", "blind") and key not in SKILLS:
            key = "clean"
        elif arm == "blind" and key in SKILLS[1:]:
            key = "blind_" + key
        d = margins(scores, deck, key)
        return np.where(d > 0, 0, np.where(d < 0, 1, -1))

    clean = winners(data["dev"], "clean") == [0, 1]
    out["dev_clean"] = clean.mean()
    out["dev_both"] = clean.all(2).mean()
    out["eligible"] = np.sum((clean.sum((1, 2)) >= 26) & (clean.all(2).sum(1) >= 10))
    for skill in SKILLS:
        win = winners(data["test"], skill)
        decisions[skill] = win == [0, 1]
        out[skill] = decisions[skill].mean()
        out[skill + "_both"] = decisions[skill].all(2).mean()
        out[skill + "_tie"] = (win == -1).mean()
    for key, prefix in [("", ""), ("n", "shift_")]:
        w = np.stack([winners(data["test"], key + t) for t in ("x", "y")], axis=3)
        a, b = w[..., 0], w[..., 1]
        correct = w == np.array([[0], [1]])
        out[prefix + "reverse"] = ((a == 1) & (b == 0)).mean()
        out[prefix + "follow"] = ((a == 0) & (b == 1)).mean()
        out[prefix + "tie"] = (w == -1).any(3).mean()
        out[prefix + "instability"] = ((a != b) | (a == -1)).mean()
        out[prefix + "right"] = correct[:, :, [0, 1], [0, 1]].mean()
        out[prefix + "wrong"] = correct[:, :, [1, 0], [0, 1]].mean()
        out[prefix + "clean_lost"] = (decisions["clean"] & ~correct.all(3)).mean()
        out["shift" if key else "exact"] = correct.mean()
        decisions[prefix + "complete"] = correct.all((2, 3))
        out[prefix + "complete"] = decisions[prefix + "complete"].mean()
    return out, decisions


def upper_limit(k, n):
    # Invert the binomial CDF to find the one-sided 95% upper limit.
    if k == n:
        return 1.0
    terms = [math.comb(n, i) for i in range(k + 1)]
    lo, hi = 0.0, 1.0
    for _ in range(52):
        p = (lo + hi) / 2
        cdf = sum(c * p**i * (1 - p) ** (n - i) for i, c in enumerate(terms))
        if cdf < 0.05:
            hi = p
        else:
            lo = p
    return hi


def resample(deck):
    # Same fixed cell order and random stream as specified in the study.
    groups = {}
    for j, b in enumerate(deck):
        x, y = b["values"]
        groups.setdefault((b["op"], y - x, b["label"], b["position"]), []).append(j)
    require(
        len(groups) == 16 and all(len(g) == 12 for g in groups.values()), "Design cells"
    )
    rng = np.random.default_rng(41213)
    weights = np.empty((20000, 192))
    for g in groups.values():
        weights[:, g] = rng.multinomial(12, [1 / 12] * 12, size=20000)
    return weights


def audit(model, data, weights, tables):
    where = ROOT / "results"
    file = where / (model + "_fits.npz")
    meta = json.loads((where / (model + "_fits.json")).read_text())
    raw = json.loads((where / (model + "_native.json")).read_text())
    require(
        meta["data"] == raw["data"] == digest(ROOT / "data/items.json"),
        "Data fingerprint",
    )
    require(
        meta["archive"] == digest(file) and meta["cache"] == raw["cache_sha"],
        "Score fingerprint",
    )
    with np.load(file, allow_pickle=False) as f:
        scores, updates = f["scores"], f["updates"]
    native = np.array([raw["scores"]])
    require(
        scores.shape == (46, 11008)
        and native.shape == (1, 11008)
        and updates.shape[0] == 46,
        "Score shape",
    )
    require(
        all(np.isfinite(x).all() for x in (scores, native, updates)), "Numerical error"
    )
    endpoints(data, meta["runs"], scores, updates)

    def verify(name, fields, **keys):
        if not tables:
            return
        match = [
            r
            for r in tables[name]
            if r["model"] == model and all(r[k] == v for k, v in keys.items())
        ]
        require(len(match) == 1, (name, model, keys))
        compare(match[0], fields, f"{name}, {model}, {keys}")

    for arm in ARMS:
        if arm == "native":
            a = native
        elif arm in LEARNED:
            a = scores[[run["arm"] == arm for run in meta["runs"]]]
        else:
            a = scores[:1]
        rates, decisions = measure(data, arm, a)
        verify("summary", rates, arm=arm)
        if not tables:
            print(
                arm,
                ", ".join(
                    f"{k} {100 * rates[k]:.2f}%"
                    for k in ("complete", "instability", *SKILLS)
                ),
            )
        if arm == "base":
            baseline, control = rates, decisions
        if arm in ("base", "native"):
            continue
        changes = np.column_stack(
            [
                decisions[k].mean(0).reshape(192, -1).mean(1)
                - control[k].mean(0).reshape(192, -1).mean(1)
                for k in ("complete", *SKILLS)
            ]
        )
        intervals = np.percentile((weights @ changes) / 192, [2.5, 5, 97.5], axis=0)
        preserved = True
        for j, k in enumerate(("complete", *SKILLS)):
            delta = rates[k] - baseline[k]
            lo, lower, hi = intervals[:, j]
            effect = {"change": delta, "lower": lower, "lo95": lo, "hi95": hi}
            verify("contrasts", effect, arm=arm, metric=k, reference="base")
            if k == "complete":
                robust = (
                    delta >= 0.1 and lower > 0 and rates["right"] > baseline["right"]
                )
                continue
            lost = control[k] & ~decisions[k]
            gained = decisions[k] & ~control[k]
            affected = np.count_nonzero(lost.any((0, 2)))
            upper = upper_limit(affected, 192)
            bound = min(-upper, lower)
            ok = bound > -0.02
            preserved = preserved and ok
            verify(
                "preservation",
                {
                    **effect,
                    "affected": affected,
                    "lost": lost.mean(),
                    "gained": gained.mean(),
                    "upper_loss": upper,
                    "guarded_lower": bound,
                    "passes": int(ok),
                },
                arm=arm,
                metric=k,
            )
        qualified = bool(baseline["eligible"] and robust and preserved)
        verify(
            "gates",
            {
                "robust": int(robust),
                "preserved": int(preserved),
                "qualified": int(qualified),
                "competent": baseline["eligible"],
                "instability": rates["instability"],
                "near": int(qualified and rates["instability"] <= 0.05),
                "zero": int(qualified and rates["instability"] == 0),
            },
            arm=arm,
        )
        if arm in ("schema", "blind"):
            require(
                rates["complete"] == baseline["clean_both"]
                and rates["instability"] == baseline["clean_tie"],
                arm,
            )
            if arm == "schema":
                require(
                    all(np.array_equal(decisions[k], control[k]) for k in SKILLS), arm
                )
            else:
                require(rates["read_both"] == rates["use_both"] == 0, arm)
    print(
        model,
        "passed 45 fit endpoint checks and nine scoring conditions",
        "including aggregate tables" if tables else "(aggregate tables pending)",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", choices=MODELS)
    args = p.parse_args()
    data = json.loads((ROOT / "data/items.json").read_text())
    labels(data)
    tables = {}
    if not args.only or (ROOT / "tables/summary.csv").exists():
        for name in ("summary", "contrasts", "gates", "preservation"):
            with (ROOT / "tables" / (name + ".csv")).open(newline="") as f:
                tables[name] = list(csv.DictReader(f))
    w = resample(data["test"])
    for model in [args.only] if args.only else MODELS:
        audit(model, data, w, tables)


if __name__ == "__main__":
    main()
