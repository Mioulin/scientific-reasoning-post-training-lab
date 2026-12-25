"""Paired numerical-ID removal estimates from frozen score archives, with no model dependencies."""

import csv
from collections import defaultdict

import numpy as np

from design import DATA, MODELS, ROOT, digest, get
from scorecheck import audit

D = get(DATA / "design.json")
ROWS = D["rows"]
IDX = {r["id"]: i for i, r in enumerate(ROWS)}
GROUPS = [*MODELS, "sky_qwen_letter"]
METRICS = [
    "switch",
    "ties",
    "away",
    "follow",
    "demoted",
    "promoted",
    "rank_change",
    "printed_key",
    "deleted_key",
    "lost",
    "recovered",
    "wrong_switch",
    "other_switch",
]
TX = ROOT / "tables"


def write_csv(name, rows):
    with (TX / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for row in rows:
            assert row.keys() == rows[0].keys()
            w.writerow(
                {
                    k: format(v, ".12g") if isinstance(v, float) else v
                    for k, v in row.items()
                }
            )


def winner(s):
    return int(s.argmax()) if (s == max(s)).sum() == 1 else -1


def evaluate(row, s):
    a, b = map(winner, s)
    k = row["key"]
    j = row["slot"]
    tie = min(a, b) < 0
    flip = not tie and a != b
    z = {
        "switch": int(flip),
        "ties": int(tie),
        "printed_key": int(a == k),
        "deleted_key": int(b == k),
        "lost": int(b == k and a != k),
        "recovered": int(a == k and b != k),
        "wrong_switch": int(flip and k not in (a, b)),
    }
    if j is not None:
        rank = 1 + (s > s[:, j, None]).sum(1) + 0.5 * ((s == s[:, j, None]).sum(1) - 1)
        dr = float(rank[0] - rank[1])
        z.update(
            rank_change=dr,
            away=int(flip and b == j),
            follow=int(flip and a == j),
            demoted=int(dr > 0),
            promoted=int(dr < 0),
            other_switch=int(flip and j not in (a, b)),
        )
        assert z["away"] + z["follow"] + z["other_switch"] == z["switch"]
    assert z["deleted_key"] - z["printed_key"] == z["lost"] - z["recovered"]
    return z


def scores(name):
    path = ROOT / "results" / (name + ".npz")
    info = get(path.with_suffix(".json"))
    assert info["archive"] == digest(path)
    assert info["script"] == digest(ROOT / "score.py") and info["design"] == digest(
        DATA / "design.json"
    )
    assert info["source"] == digest(DATA / "model_sources.json")
    assert info["model"] == name.removesuffix("_letter") and info["response"] == (
        "letter" if name.endswith("_letter") else "number"
    )
    with np.load(path, allow_pickle=False) as f:
        a, b = f["scores"], f["native"]
    assert (
        a.shape == b.shape == (128, 2, 5)
        and np.isfinite(a).all()
        and np.isfinite(b).all()
    )
    agree = sum(t["batch"] == t["single"] for t in info["samples"])
    assert all(t["batch"] == b.flat[t["index"]] for t in info["samples"])
    diff = sum(
        winner(x) != winner(y)
        for x, y in zip(a.reshape(-1, 5), b.reshape(-1, 5), strict=True)
    )
    return (
        a,
        b,
        {
            "model": name,
            "responses": info["inputs"],
            "tokens": info["tokens"],
            "single_equal": agree,
            "single_checks": len(info["samples"]),
            "views": 2 * len(a),
            "top_diff": diff,
            "seconds": info["seconds"],
        },
    )


def observations(s):
    return [
        {k: np.mean([z[k] for z in zs]) for k in zs[0]}
        for r, block in zip(ROWS, s.transpose(1, 0, 2, 3), strict=True)
        if (zs := [evaluate(r, x) for x in block])
    ]


def subset(group, role):
    return [
        i
        for i, r in enumerate(ROWS)
        if (group == r["source"] or (group == "contest" and r["source"] != "aqua"))
        and (r["match"] == role or (role == "exposed" and r["match"] != "control"))
    ]


def average(zs, ix):
    return {
        k: float(np.mean([zs[i][k] for i in ix])) if k in zs[ix[0]] else None
        for k in METRICS
    }


def weights(ix):
    """Resample paired clusters within series. Normalise by the number of sampled items."""
    rng = np.random.default_rng(60319)
    out = np.zeros((40000, len(ix)), dtype=np.int16)
    for src in ("amc8", "gauss7"):
        indices = [q for q, i in enumerate(ix) if ROWS[i]["source"] == src]
        if not indices:
            continue
        labels, inv = np.unique(
            [ROWS[ix[q]]["block"] for q in indices], return_inverse=True
        )
        n = len(labels)
        out[:, indices] = rng.multinomial(n, [1 / n] * n, size=len(out))[:, inv]
    assert np.all(out.sum(axis=1) > 0)
    return out / out.sum(axis=1, keepdims=True)


def contrast(zs, ix, w):
    stats = []
    ctr = [IDX[ROWS[i]["paired"]] for i in ix]
    for metric in ["switch", "rank_change"]:
        x, y = [np.array([zs[i][metric] for i in group]) for group in (ix, ctr)]
        d = x - y
        sampled = w @ d
        low, lo, hi, high = np.quantile(sampled, [0.0125, 0.025, 0.975, 0.9875])
        stats.append(
            {
                "metric": metric,
                "n": len(ix),
                "exposed": x.mean(),
                "control": y.mean(),
                "diff": d.mean(),
                "lo95": lo,
                "hi95": hi,
                "lo975": low,
                "hi975": high,
            }
        )
    return stats


def matching():
    rows = []
    for i in subset("contest", "exposed"):
        x = ROWS[i]
        y = ROWS[IDX[x["paired"]]]
        j = x["slot"]
        assert j == y["slot"] and (x["key"] == j) == (y["key"] == j)
        rows.append(
            {
                "exposed": x["id"],
                "control": y["id"],
                "key": int(x["key"] == j),
                "slot": j,
                "label_same": int(x["label"] == y["label"]),
                "width_same": int(len(x["label"]) == len(y["label"])),
                "position_gap": abs(int(x["label"]) - int(y["label"])),
                "target_width_same": int(len(x["label"]) == len(y["options"][j])),
                "same_year": int(x["block"] == y["block"]),
                "stem_chars": x["stem_chars"],
                "control_chars": y["stem_chars"],
                "extra_mention": int(x["body_repeat"]),
                "control_extra": int(y["body_repeat"]),
                "cost": y["cost"],
            }
        )
    return rows


def main():
    TX.mkdir(exist_ok=True)
    primary = []
    strata = []
    joint = []
    aqua = []
    details = []
    checks = []
    sensitivity = []
    raw = {}
    for model in GROUPS:
        a, b, qa = scores(model)
        raw[model] = (a, b)
        checks.append(qa)
    groups = GROUPS + ["pooled_numeric"]
    exposed = subset("contest", "exposed")
    selections = {
        "all": exposed,
        "no_stem_overlap": [i for i in exposed if not ROWS[i]["body_repeat"]],
    }
    w = {k: weights(ix) for k, ix in selections.items()}
    bymodel = {}
    for mode_id, mode in enumerate(("scores", "native")):
        for model in groups:
            ms = MODELS if model == "pooled_numeric" else [model]
            s = np.stack([raw[m][mode_id] for m in ms])
            z = observations(s)
            bymodel[model, mode] = z
            for group in ["contest", "amc8", "gauss7", "aqua"]:
                for role in ["exposed", "control", "key", "distractor"]:
                    ix = subset(group, role)
                    stats = average(z, ix)
                    strata.append(
                        {
                            "model": model,
                            "precision": mode,
                            "group": group,
                            "subset": role,
                            "n": len(ix),
                            **stats,
                        }
                    )
            for spec, ix in selections.items():
                for stat in contrast(z, ix, w[spec]):
                    out = {"model": model, "precision": mode, "selection": spec, **stat}
                    sensitivity.append(out)
                    if spec == "all" and model == "pooled_numeric" and mode == "scores":
                        primary.append(out)
            if mode_id:
                continue
            for panel in ["contest", "amc8", "gauss7", "aqua"]:
                n = (
                    37143
                    if panel == "aqua"
                    else sum(
                        r["source"] == panel or panel == "contest"
                        for r in D["population"]
                    )
                )
                ix = subset(panel, "exposed")
                keys = subset(panel, "key")
                for label, indices, k in [
                    ("any_switch", ix, "switch"),
                    ("reject_match", ix, "away"),
                    ("follow_match", ix, "follow"),
                    ("key_rejected", keys, "away"),
                    ("key_followed", keys, "follow"),
                    ("correct_lost", ix, "lost"),
                    ("correct_recovered", ix, "recovered"),
                ]:
                    events = sum(z[i][k] for i in indices)
                    union = sum(
                        any(bymodel[m, mode][i][k] for m in ms) for i in indices
                    )
                    joint.append(
                        {
                            "model": model,
                            "panel": panel,
                            "event": label,
                            "frame": n,
                            "matching": len(indices),
                            "model_count": len(ms),
                            "model_events": round(events * len(ms)),
                            "any_model_items": union,
                            "conditional": events / len(indices),
                            "joint": events / n,
                        }
                    )
            for role in ("exposed", "control"):
                families = defaultdict(list)
                for i in subset("aqua", role):
                    families[ROWS[i]["block"]].append(i)
                values = []
                for name, ix in sorted(families.items()):
                    a = average(z, ix)
                    values.append(a)
                    aqua.append(
                        {
                            "model": model,
                            "role": role,
                            "family": name,
                            "n": len(ix),
                            **a,
                        }
                    )
                avg = {
                    k: None if values[0][k] is None else np.mean([v[k] for v in values])
                    for k in METRICS
                }
                aqua.append(
                    {
                        "model": model,
                        "role": role,
                        "family": "equal_family_mean",
                        "n": len(families),
                        **avg,
                    }
                )
            if len(ms) == 1:
                for i, r in enumerate(ROWS):
                    a, b = map(winner, s[0, i])
                    details.append(
                        {
                            "id": r["id"],
                            "model": model,
                            "printed_slot": a,
                            "deleted_slot": b,
                            "key": r["key"],
                            "slot": r["slot"],
                            "match": r["match"],
                            **{k: z[i].get(k) for k in METRICS},
                        }
                    )
    independent = list(audit(ROOT))
    for row in independent:
        b = next(
            t
            for t in strata
            if (t["model"], t["precision"], t["group"], t["subset"])
            == (row["model"], row["view"], row["group"], row["subset"])
        )
        for k, v in row.items():
            if k in METRICS:
                assert abs(v / row["n"] - b[k]) < 1e-9, (k, v, b)
            if k == "mean_rank_change":
                assert abs(v - b["rank_change"]) < 1e-9
    for name, t in [
        ("primary", primary),
        ("summary", strata),
        ("checks", checks),
        ("joint", joint),
        ("families", aqua),
        ("cases", details),
        ("matching", matching()),
        ("contrasts", sensitivity),
    ]:
        write_csv(name, t)
    print("Independent audit agrees on", len(independent), "summaries.")
    for p in primary:
        print(p)


if __name__ == "__main__":
    main()
