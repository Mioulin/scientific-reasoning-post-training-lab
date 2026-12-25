"""Experiment 7. Paired comparisons on the frozen set, using only NumPy and released scores."""

import csv
import re
from collections import defaultdict

import numpy as np

from design import DATA, FORMATS, MODELS, ROOT, digest, get

D = get(DATA / "design.json")
ROWS = D["rows"]
INDEX = {r["id"]: i for i, r in enumerate(ROWS)}
ALL = np.arange(len(ROWS))
CONTEST = np.array([i for i, r in enumerate(ROWS) if r["source"] != "aqua"])
EXPOSED = np.array([i for i in CONTEST if ROWS[i]["match"] != "control"])
CONTROL = np.array([INDEX[ROWS[i]["paired"]] for i in EXPOSED])
KEYS = EXPOSED[[ROWS[i]["match"] == "key" for i in EXPOSED]]
FOILS = np.array([i for i in EXPOSED if i not in KEYS])
AQUA = np.array(
    [i for i, r in enumerate(ROWS) if r["source"] == "aqua" and r["match"] != "control"]
)
ACONTROL = np.array(
    [i for i, r in enumerate(ROWS) if r["source"] == "aqua" and r["match"] == "control"]
)
TARGET = np.array([r["slot"] if r["slot"] is not None else -1 for r in ROWS])
LABEL = np.array([r["key"] for r in ROWS])
T = ROOT / "tables"
GROUPS = {"pooled": MODELS, "both_8b": MODELS[1:], **{m: [m] for m in MODELS}}
MARGINS = {"rank": 0.25, "switch": 0.05}
SETS = {
    "contest": CONTEST,
    "match": EXPOSED,
    "control": CONTROL,
    "key": KEYS,
    "foil": FOILS,
    "aqua": AQUA,
    "aqua_control": ACONTROL,
}


def write(name, rows):
    T.mkdir(exist_ok=True)
    with (T / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for row in rows:
            assert row.keys() == rows[0].keys()
            w.writerow(
                {
                    k: (format(v, ".12g") if isinstance(v, (np.floating, float)) else v)
                    for k, v in row.items()
                }
            )


def path(m, f):
    return ROOT / "results" / (m + ("" if f == "number" else "_" + f) + ".npz")


def load(m, f):
    p = path(m, f)
    meta = get(p.with_suffix(".json"))
    assert meta["archive"] == digest(p) and meta["source"] == digest(
        DATA / "model_sources.json"
    )
    assert (
        meta["design"] == digest(DATA / "design.json")
        and meta["response"] == f
        and meta["model"] == m
    )
    old = get(DATA / "inherited.json")
    legacy = (
        str(p.relative_to(ROOT)) in old["files"]
        and meta["script"] == old["source_scorer"]
    )
    if legacy:
        assert meta["script"] == old["source_scorer"]
        for file in (p, p.with_suffix(".json")):
            assert digest(file) == old["files"][str(file.relative_to(ROOT))]
    else:
        assert meta["script"] == digest(ROOT / "score.py") and meta[
            "input_hash"
        ] == digest(DATA / (f + "_inputs.json"))
    token = get(DATA / (m + "_tokens.json"))[f]
    assert (
        token["token_hash"] == meta["token_sha256"]
        and token["tokens"] == meta["tokens"]
    )
    with np.load(p, allow_pickle=False) as arr:
        a = arr["scores"]
        b = arr["native"]
    assert (
        a.shape == b.shape == (128, 2, 5)
        and np.isfinite(a).all()
        and np.isfinite(b).all()
    )
    samples = meta["samples"]
    assert all(b.flat[r["index"]] == r["batch"] for r in samples)
    check = sum(
        int(np.sign(x["batch"] - y["batch"]) == np.sign(x["single"] - y["single"]))
        for x, y in zip(samples[::2], samples[1::2], strict=True)
    )
    count = np.array(token["response_counts"])
    qa = {
        "model": m,
        "format": f,
        "inherited": int(legacy),
        "n": meta["inputs"],
        "tokens": meta["tokens"],
        "max_total": token["max_input"],
        "mean_answer": count.mean(),
        "shortest": count.min(),
        "longest": count.max(),
        "equal_lengths": token["equal_menu_lengths"],
        "solo_pairs": len(samples) // 2,
        "solo_agree": check,
        "native_diff": (win(a) != win(b)).sum(),
    }
    return a, b, qa


def win(s):
    return np.where((s == s.max(-1, keepdims=True)).sum(-1) == 1, s.argmax(-1), -1)


def metrics(s):
    """One checkpoint and response format. Dimensions are problem, label state and answer."""
    a, b = win(s).T
    k = LABEL
    ix = TARGET
    tie = (a < 0) | (b < 0)
    switch = (a != b) & ~tie
    x = s[ALL, :, ix][:, :, None]
    rank = 1 + (s > x).sum(-1) + 0.5 * ((s == x).sum(-1) - 1)
    first, second = rank.T
    d = {
        "printed": a == k,
        "deleted": b == k,
        "both": (a == k) & (b == k),
        "tie": tie,
        "switch": switch,
        "lost": (b == k) & (a != k),
        "gained": (a == k) & (b != k),
        "wrong_switch": switch & (a != k) & (b != k),
        "away": switch & (b == ix),
        "follow": switch & (a == ix),
        "demoted": first > second,
        "promoted": first < second,
        "rank": first - second,
    }
    d = {key: vals.astype(float) for key, vals in d.items()}
    for key in ["rank", "away", "follow", "demoted", "promoted"]:
        d[key][ix == -1] = np.nan
    assert np.array_equal(d["printed"] - d["deleted"], d["gained"] - d["lost"])
    return d


def weight(indices):
    rng = np.random.default_rng(70341)
    c = np.zeros((40000, len(indices)), dtype=np.int16)
    for src in ["amc8", "gauss7"]:
        pos = [j for j, i in enumerate(indices) if ROWS[i]["source"] == src]
        if not pos:
            continue
        yr, idx = np.unique(
            [ROWS[indices[j]]["block"] for j in pos], return_inverse=True
        )
        k = len(yr)
        c[:, pos] = rng.multinomial(k, [1 / k] * k, size=len(c))[:, idx]
    return c / c.sum(1, keepdims=True)


def interval(w, x, alpha=0.05):
    q = np.quantile(w @ x, [alpha / 2, 1 - alpha / 2])
    return [float(q[0]), float(q[1])]


def test(z, ix, w):
    ctrl = [INDEX[ROWS[i]["paired"]] for i in ix]
    for metric, limit in MARGINS.items():
        base = z["number"][metric][ix] - z["number"][metric][ctrl]
        for f in FORMATS:
            a = z[f][metric][ix]
            b = z[f][metric][ctrl]
            res = a - b
            delta = res - base
            lo, hi = interval(w, res)
            elo, ehi = interval(w, res, 0.1 / 3)
            dlo, dhi = interval(w, delta, 0.05 / 6)
            yield {
                "format": f,
                "endpoint": metric,
                "n": len(ix),
                "match": a.mean(),
                "control": b.mean(),
                "excess": res.mean(),
                "lower95": lo,
                "upper95": hi,
                "equiv_low": elo,
                "equiv_high": ehi,
                "margin": limit,
                "equivalent": int(elo > -limit + 1e-12 and ehi < limit - 1e-12),
                "required_margin": max(abs(elo), abs(ehi)),
                "change": delta.mean(),
                "change_low": dlo,
                "change_high": dhi,
                "reduced": int(dhi < -1e-12),
            }


def aggregate(m, group):
    return {
        f: {
            k: np.mean([m[name, f][k] for name in group], axis=0)
            for k in m[group[0], f]
        }
        for f in FORMATS
    }


def mstats(d, ix):
    return {
        k: (float(v[ix].mean()) if np.isfinite(v[ix]).all() else None)
        for k, v in d.items()
    }


def run():
    assert np.array_equal(np.sort(np.r_[EXPOSED, CONTROL]), CONTEST)
    assert len(EXPOSED) == len(CONTROL) == 57 and len(KEYS) == 12
    assert np.array_equal(TARGET[EXPOSED], TARGET[CONTROL])
    assert np.array_equal((TARGET == LABEL)[EXPOSED], (TARGET == LABEL)[CONTROL])
    sols = get(DATA / "solutions.json")
    rep = np.array(
        [
            bool(
                re.search(
                    r"(?<!\d)" + r["label"] + r"(?!\d)",
                    sols[r["id"]].split("{answer}")[0],
                )
            )
            for r in ROWS
        ]
    )
    masks = {
        "all": EXPOSED,
        "no_stem_repeat": np.array([i for i in EXPOSED if not ROWS[i]["body_repeat"]]),
        "no_work_repeat": EXPOSED[~rep[EXPOSED]],
        "work_repeat": EXPOSED[rep[EXPOSED]],
    }
    print("Pair counts", [(k, len(ix)) for k, ix in masks.items()])
    weights = {key: weight(ix) for key, ix in masks.items() if len(ix)}
    archives = {(m, f): load(m, f) for m in MODELS for f in FORMATS}
    summaries = []
    effects = []
    quality = []
    decisions = []
    families = []
    position = []
    for idx, prec in enumerate(["main", "native"]):
        model_stats = {k: metrics(v[idx]) for k, v in archives.items()}
        if idx == 0:
            for (name, f), z in model_stats.items():
                s = archives[name, f][idx]
                top = win(s)
                for i, r in enumerate(ROWS):
                    decisions.append(
                        {
                            "model": name,
                            "format": f,
                            "id": r["id"],
                            "label": r["label"],
                            "key": r["key"],
                            "target": r["slot"],
                            "printed_winner": top[i, 0],
                            "deleted_winner": top[i, 1],
                            "work_repeat": int(rep[i]),
                            **{
                                k: (v[i] if np.isfinite(v[i]) else None)
                                for k, v in z.items()
                            },
                        }
                    )
                for j, state in enumerate(["printed", "deleted"]):
                    a = top[CONTEST, j]
                    counts = [int((a == k).sum()) for k in range(5)]
                    position.append(
                        {
                            "model": name,
                            "format": f,
                            "state": state,
                            "n": len(a),
                            **dict(zip("ABCDE", counts, strict=True)),
                            "ties": int((a < 0).sum()),
                            "max_fraction": max(counts) / len(a),
                        }
                    )
        for group, models in GROUPS.items():
            z = aggregate(model_stats, models)
            pref = {"precision": prec, "group": group}
            for tag, ix in masks.items():
                if tag != "all" and (idx != 0 or group != "pooled"):
                    continue
                if not len(ix):
                    continue
                for r in test(z, ix, weights[tag]):
                    effects.append({**pref, "slice": tag, **r})
            for f, d in z.items():
                for name, ix in SETS.items():
                    summaries.append(
                        {
                            **pref,
                            "format": f,
                            "subset": name,
                            "n": len(ix),
                            "models": len(models),
                            **mstats(d, ix),
                        }
                    )
                if idx:
                    continue
                for metric in ["printed", "deleted", "both"]:
                    for arm, indices in [
                        ("all", [EXPOSED, CONTROL]),
                        ("match", [EXPOSED]),
                        ("control", [CONTROL]),
                    ]:
                        avg = np.mean([d[metric][ix] for ix in indices], axis=0)
                        delta = avg - np.mean(
                            [z["number"][metric][ix] for ix in indices], axis=0
                        )
                        lo, hi = interval(weights["all"], delta)
                        quality.append(
                            {
                                "group": group,
                                "format": f,
                                "subset": arm,
                                "metric": metric,
                                "accuracy": avg.mean(),
                                "change": delta.mean(),
                                "lo95": lo,
                                "hi95": hi,
                            }
                        )
                for tag, ix in [("exposed", AQUA), ("control", ACONTROL)]:
                    fam = defaultdict(list)
                    for i in ix:
                        fam[ROWS[i]["block"]].append(i)
                    av = []
                    for block, items in sorted(fam.items()):
                        av.append(mstats(d, items))
                        families.append(
                            {
                                "group": group,
                                "format": f,
                                "subset": tag,
                                "family": block,
                                "n": len(items),
                                **av[-1],
                            }
                        )
                    mean = {
                        k: (None if av[0][k] is None else np.mean([v[k] for v in av]))
                        for k in av[0]
                    }
                    families.append(
                        {
                            "group": group,
                            "format": f,
                            "subset": tag,
                            "family": "equal_weight",
                            "n": len(av),
                            **mean,
                        }
                    )
    primary = [
        r
        for r in effects
        if r["group"] == "pooled" and r["precision"] == "main" and r["slice"] == "all"
    ]
    for tag, recs in [
        ("primary", primary),
        ("comparisons", effects),
        ("quality", quality),
        ("summary", summaries),
        ("cases", decisions),
        ("tokens", [v[2] for v in archives.values()]),
        ("families", families),
        ("positions", position),
    ]:
        write(tag, recs)
    for r in primary:
        print(
            r["format"],
            r["endpoint"],
            "residual",
            round(r["excess"], 4),
            "equiv",
            r["equivalent"],
            "reduced",
            r["reduced"],
        )


if __name__ == "__main__":
    run()
