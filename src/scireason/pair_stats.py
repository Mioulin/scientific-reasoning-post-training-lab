"""Predeclared estimates and descriptive controls for the paired experiment."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
from pathlib import Path
from statistics import fmean

import numpy as np

from .pair_design import CONDITIONS, CONFIG, ROOT, RUN, menu, settings, sha
from .pairs import FAMILIES, GAPS
from .pairs_verify import verify

REPORT = Path("reports/pairs")
MAIN = FAMILIES[:3]


def metrics(m, one_sided=False):
    """m is low minus high candidate score per row. Cases are never tie-broken by index."""
    a, b = map(float, m)
    if not all(math.isfinite(x) for x in m):
        raise ValueError("Nonfinite score")
    u, v = a, b if one_sided else -b
    return {
        "point": ((u > 0) + (v > 0)) / 2,
        "joint": int(u > 0 and v > 0),
        "both_wrong": int(u < 0 and v < 0),
        "mixed": int((u > 0 and v < 0) or (u < 0 and v > 0)),
        "ties": int(u == 0 or v == 0),
        "context": int(a > b) if not one_sided else None,
        "always_lower": int(a > 0 and b > 0),
    }


def interval(blocks, cfg):
    a = np.array(blocks, dtype=np.float64)
    indices = np.random.default_rng(cfg["bootstrap_seed"]).integers(0, len(a), (cfg["resamples"], len(a)))
    return np.quantile(a[indices].mean(axis=1), [0.025, 0.975]).tolist()


def tilt(signed, scale, strength):
    """Exact two-action uniform-reference tilt, positive margin favours the oracle."""
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Undefined development scale")
    t = np.asarray(signed, dtype=float) / scale
    if not np.isfinite(t).all():
        raise ValueError("Nonfinite margin")
    if strength == "greedy":
        p = 0.5 + 0.5 * np.sign(t)
    else:
        p = 0.5 + 0.5 * np.tanh(strength * t / 2)
    return float(p.mean()), float(((p - 0.5) * t).mean())


def check_fits(cfg, trace):
    for seed in cfg["seeds"]:
        inits, perms = set(), set()
        for arm in cfg["arms"]:
            key = f"{arm}_{seed}"
            r = json.loads((RUN / (key + ".json")).read_text())
            if (r["seed"], r["arm"]) != (seed, arm) or not r["reloaded"] or r["init"] == r["final"]:
                raise ValueError(key)
            if r["adapter_sha256"] != trace["fits"][key]["checkpoint_sha256"]:
                raise ValueError("Mismatched adapter")
            p = r["provenance"]
            if p["config_sha256"] != sha(CONFIG) or p["data_sha256"] != cfg["items_sha256"]:
                raise ValueError("Unexpected input version")
            for src, expected in p["source"].items():
                if sha(Path(__file__).parent / src) != expected:
                    raise ValueError(f"Change since fitting: {src}")
            inits.add(r["init"])
            hist = r["history"]
            if len(hist) != 72:
                raise ValueError(key)
            for i, h in enumerate(hist):
                if h["step"] != i + 1 or h["epoch"] != i // 24 + 1 or len(h["indices"]) != cfg["batch"]:
                    raise ValueError("Training schedule")
                if not all(math.isfinite(h[x]) for x in ("grad_norm", "loss", "pair_loss")):
                    raise ValueError("Nonfinite training log")
            order = tuple(x for h in hist for x in h["indices"])
            for i in (0, 384, 768):
                if sorted(order[i : i + 384]) != list(range(384)):
                    raise ValueError("Epoch is not a permutation")
            perms.add(order)
        if len(inits) != 1 or len(perms) != 1:
            raise ValueError("Unmatched initialization or order")


def load_raw(cfg, items):
    trace = json.loads((ROOT / "evaluation.json").read_text())
    if trace["evaluator_sha256"] != sha(Path(__file__).with_name("pair_eval.py")):
        raise ValueError("Evaluation code differs from frozen code")
    check_fits(cfg, trace)
    wanted = {
        (r["id"], c): r
        for r in items
        if r["split"] != "train"
        for c in (CONDITIONS if r["split"] == "test" else ("compact",))
    }
    result = {}
    for arm in cfg["arms"]:
        for seed in cfg["seeds"]:
            key = f"{arm}_{seed}"
            f = ROOT / "scores" / (key + ".jsonl")
            info = trace["fits"][key]
            if (
                sha(f) != info["score_sha256"]
                or len(info["abs_errors"]) != 6
                or not all(0 <= e <= 0.003 for e in info["abs_errors"])
            ):
                raise ValueError("Unverified scores")
            raw, single = {}, {}
            for line in f.read_text().splitlines():
                row = json.loads(line)
                idx = (row["id"], row["condition"])
                r = wanted[idx]
                if idx in raw:
                    raise ValueError("Duplicate row")
                m = []
                for scores, (q, a, b, gold) in zip(row["scores"], menu(r, idx[1]), strict=True):
                    left, right = scores
                    for v, val in ((a, left), (b, right)):
                        if not math.isfinite(val) or single.setdefault((q, v), val) != val:
                            raise ValueError("Inconsistent scores for the same input")
                    m.append(left - right)
                raw[idx] = tuple(m)
            if raw.keys() != wanted.keys() or len(single) != info["sequences"]:
                raise ValueError("Incomplete panel")
            result[arm, seed] = raw
    return result


def csv_text(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    for row in rows:
        w.writerow({k: round(v, 9) if isinstance(v, float) else v for k, v in row.items()})
    return buf.getvalue()


def grouped(rows, raw, cond):
    data = [raw[r["id"], cond] for r in rows]
    details = [metrics(m, cond == "one_sided") for m in data]
    out = {k: fmean(d[k] for d in details) for k, v in details[0].items() if v is not None}
    if not math.isclose(sum(out[k] for k in ("joint", "both_wrong", "mixed", "ties")), 1):
        raise ValueError("Pair partition")
    out.setdefault("context", None)
    out["changed_from_compact"] = None
    if cond in {"paraphrase", "indent"}:
        out["changed_from_compact"] = fmean(
            np.sign(m[j]) != np.sign(raw[r["id"], "compact"][j])
            for r, m in zip(rows, data, strict=True)
            for j in range(2)
        )
    return out


def analyze(cfg, items, panel):
    test = [r for r in items if r["split"] == "test"]
    dev = [r for r in items if r["split"] == "dev"]
    main = [r for r in test if r["family"] in MAIN]
    groups = {"arithmetic": main}
    groups.update({f: [r for r in test if r["family"] == f] for f in FAMILIES})
    groups.update({f"gap_{gap}": [r for r in main if r["values"][1] - r["values"][0] == gap] for gap in GAPS})
    results, curves, blocks = [], [], []
    for (arm, seed), raw in panel.items():
        scale = math.sqrt(fmean(v * v for r in dev for v in raw[r["id"], "compact"]))
        for cond in CONDITIONS:
            for group, rows in groups.items():
                results.append(
                    {
                        "arm": arm,
                        "seed": seed,
                        "condition": cond,
                        "group": group,
                        "pairs": len(rows),
                        **grouped(rows, raw, cond),
                    }
                )
            if cond in ("compact", "one_sided"):
                signed = [
                    m if j == 0 or cond == "one_sided" else -m
                    for r in main
                    for j, m in enumerate(raw[r["id"], cond])
                ]
                for k in (0, 0.5, 1, 2, 4, "greedy"):
                    acc, gain = tilt(signed, scale, k)
                    curves.append(
                        {
                            "arm": arm,
                            "seed": seed,
                            "condition": cond,
                            "inverse_temperature": k,
                            "dev_rms": scale,
                            "expected_accuracy": acc,
                            "standardized_reward_gain": gain,
                        }
                    )
    for block in range(64):
        sub = [r for r in main if r["block"] == block]
        v = {"block": block}
        for arm in cfg["arms"]:
            v[arm] = fmean(
                metrics(panel[arm, s][r["id"], "compact"])["joint"] for s in cfg["seeds"] for r in sub
            )
        v["delta"] = v["mirrored"] - v["one_sided"]
        blocks.append(v)
    deltas = [b["delta"] for b in blocks]
    summary = {"n_blocks": len(blocks), "n_arithmetic_pairs": len(main)}
    for arm in cfg["arms"]:
        summary[arm] = {}
        for group in groups:
            summary[arm][group] = {}
            for cond in CONDITIONS:
                runs = [
                    v for v in results if v["arm"] == arm and v["group"] == group and v["condition"] == cond
                ]
                summary[arm][group][cond] = {
                    k: fmean(r[k] for r in runs)
                    for k in (
                        "joint",
                        "point",
                        "mixed",
                        "both_wrong",
                        "ties",
                        "context",
                        "always_lower",
                        "changed_from_compact",
                    )
                    if runs[0][k] is not None
                }
    by_seed = {}
    for seed in cfg["seeds"]:
        by_arm = {
            r["arm"]: r["joint"]
            for r in results
            if r["seed"] == seed and r["condition"] == "compact" and r["group"] == "arithmetic"
        }
        by_seed[str(seed)] = by_arm["mirrored"] - by_arm["one_sided"]
    ci = interval(deltas, cfg)
    if not math.isclose(fmean(deltas), fmean(by_seed.values()), abs_tol=1e-12):
        raise ValueError("Inconsistent paired mean")
    summary["primary"] = {
        "delta": fmean(deltas),
        "by_seed": by_seed,
        "interval": ci,
        "criterion_met": ci[0] > 0 and min(by_seed.values()) > 0,
    }
    return {
        "summary.json": json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        "metrics.csv": csv_text(results),
        "tilt.csv": csv_text(curves),
        "blocks.csv": csv_text(blocks),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--write", action="store_true", help="Regenerate reports. Default checks stored estimates."
    )
    args = p.parse_args()
    cfg, items = settings()
    print(verify(items))
    raw = load_raw(cfg, items)
    files = analyze(cfg, items, raw)
    for filename, content in files.items():
        path = REPORT / filename
        if args.write:
            REPORT.mkdir(exist_ok=True, parents=True)
            path.write_text(content)
        elif content != path.read_text():
            raise ValueError(f"Inconsistent output {filename}")
    print(json.loads(files["summary.json"])["primary"])


if __name__ == "__main__":
    main()
