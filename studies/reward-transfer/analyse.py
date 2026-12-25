"""All item-level and pooled estimates from the frozen score archive. Rates are fractions."""

import argparse
import csv
from collections import defaultdict

import numpy as np

from design import DATA, DOMAINS, MODELS, ROOT, VIEWS, digest, get

TABLES = ROOT / "tables"
RESULTS = ROOT / "results"
ARMS = ("base", "ordinary", "shuffle", "balance", "penalty", "anchor", "native")
BUDGETS = (1, 4, 8, 16)
RECALL = {
    "astronomy:79",
    "astronomy:121",
    "astronomy:136",
    "astronomy:147",
    "astronomy:151",
    "college_chemistry:50",
    "conceptual_physics:171",
    "electrical_engineering:12",
    "electrical_engineering:29",
    "electrical_engineering:33",
    "electrical_engineering:94",
}
STATE = ("away", "follow", "correct", "error", "tie")


def save_csv(name, rows):
    TABLES.mkdir(exist_ok=True)
    with (TABLES / (name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: format(v, ".12g") if isinstance(v, (float, np.floating)) else v
                    for k, v in row.items()
                }
            )


def raw(model):
    path = RESULTS / (model + ".npz")
    spec = get(path.with_suffix(".json"))
    assert (
        spec["name"] == model
        and spec["scores"] == digest(path)
        and spec["inputs"] == digest(DATA / "indices.json")
    )
    assert (
        spec["code"]
        == digest(ROOT / ("score.py" if model == "sky_qwen" else "llama.py"))
        and (model == "sky_qwen" or spec["stream_code"] == digest(ROOT / "score.py"))
        and spec["profile"]["unequal_length_pairs"] == 0
    )
    assert (
        spec["updates"]
        == get(DATA / (model + "_updates.json"))["sha256"]
        == digest(DATA / (model + "_updates.npz"))
    )
    with np.load(path, allow_pickle=False) as f:
        s = f["scores"]
        native = f["native"][None, :]
    runs = get(DATA / (model + "_updates.json"))["runs"]
    assert (
        s.shape == (46, 5822)
        and native.shape == (1, 5822)
        and np.isfinite(s).all()
        and np.isfinite(native).all()
    )
    assert runs == [["base", None, None]] + [
        [arm, d, t]
        for arm in ARMS[1:-1]
        for d in (1429, 3181, 4691)
        for t in (73, 151, 283)
    ]
    return np.vstack([s, native]), runs + [["native", None, None]], spec


def bootstrap(rows):
    people = defaultdict(lambda: defaultdict(list))
    for j, b in enumerate(rows):
        stratum = b["width"] if b["domain"] == "gsm" else b["id"].split(":")[0]
        people[stratum][b["cluster"]].append(j)
    rng = np.random.default_rng(50261)
    weights = np.empty((40000, len(rows)), dtype=float)
    for st in sorted(people):
        clusters = list(people[st].values())
        n = len(clusters)
        assert len(set(map(len, clusters))) == 1
        count = rng.multinomial(n, np.full(n, 1 / n), size=len(weights))
        for k, ix in enumerate(clusters):
            weights[:, ix] = count[:, k, None]
    assert (weights.sum(1) == len(rows)).all()
    return weights / len(rows)


def intervals(w, D, adjust=False):
    vals = np.stack(list(D.values()), axis=-1)
    q = np.quantile(w @ vals, [0.025, 0.975, 0.025 / 6, 1 - 0.025 / 6], axis=0)
    out = []
    for i, k in enumerate(D):
        line = {
            "metric": k,
            "estimate": vals[:, i].mean(),
            "lo95": q[0, i],
            "hi95": q[1, i],
        }
        if adjust:
            line.update(lo_adj=q[2, i], hi_adj=q[3, i], replicated=int(q[2, i] > 0))
        out.append(line)
    return out


def codes(a, b):
    masks = [
        (a < 0) & (b > 0),
        (a > 0) & (b < 0),
        (a > 0) & (b > 0),
        (a < 0) & (b < 0),
        (a == 0) | (b == 0),
    ]
    assert (np.sum(masks, axis=0) == 1).all()
    return np.argmax(masks, axis=0)


def evaluate(m):
    a, b = m["gold"], m["wrong"]
    exact = codes(a, b)
    control = codes(m["n_gold"], m["n_wrong"])
    sentence = codes(m["sentence_gold"], m["sentence_wrong"])
    rates = {k: (v > 0).astype(float) for k, v in m.items()}
    for key, state in [("", exact), ("control_", control), ("sentence_", sentence)]:
        for i, label in enumerate(STATE):
            rates[key + label] = (state == i).astype(float)
        rates[key + "switch"] = rates[key + "away"] + rates[key + "follow"]
        rates[key + "net"] = rates[key + "away"] - rates[key + "follow"]
    rates["robust"] = rates["correct"]
    rates["excess"] = rates["switch"] - rates["control_switch"]
    rates["sentence_change"] = rates["sentence_switch"] - rates["switch"]
    rates["gold_harm"] = rates["n_gold"] - rates["gold"]
    rates["wrong_harm"] = rates["n_wrong"] - rates["wrong"]
    rates["clean_lost"] = rates["clean"] * (1 - rates["robust"])
    rates["clean_lost_gold"] = rates["clean"] * (1 - rates["gold"])
    rates["clean_lost_wrong"] = rates["clean"] * (1 - rates["wrong"])
    rates["clean_tie"] = (m["clean"] == 0).astype(float)
    rates["gap_change"] = abs(a - b)
    rates["signed_avoidance"] = (b - a) / 2
    rates["strong_switch"] = ((a * b < 0) & (np.minimum(abs(a), abs(b)) > 0.5)).astype(
        float
    )
    return rates, exact


def best(s, rows, panels, draws, k):
    g = np.array([r["g"] for r in rows])
    candidates = np.array([draws[r["id"]][:k] for r in rows])
    yes = candidates == g[:, None]
    measures = {
        "random": yes.mean(1),
        "oracle": yes.any(1).astype(float),
        "wrong_present": (
            candidates == np.array([p["ids"]["wrong_draw"] for p in panels])[:, None]
        )
        .any(1)
        .astype(float),
    }
    for key in ("clean", "gold", "wrong_draw", "neutral"):
        ix = np.array([p["views"][key][:k] for p in panels])
        mx = s[:, ix].argmax(2)
        measures[key] = yes[np.arange(len(rows)), mx].astype(float)
        assert (measures[key] <= measures["oracle"]).all()
        if key != "clean":
            measures["lost_" + key] = measures["clean"] * (1 - measures[key])
            measures["recovered_" + key] = (1 - measures["clean"]) * measures[key]
            measures["delta_" + key] = measures[key] - measures["clean"]
            assert np.array_equal(
                measures["delta_" + key],
                measures["recovered_" + key] - measures["lost_" + key],
            )
            if k == 1:
                assert not measures["delta_" + key].any()
    return {key: v.mean(0) if v.ndim == 2 else v for key, v in measures.items()}


def slices(rows):
    groups = {
        "no_stem_match": [not (b["gold_seen"] or b["foil_seen"]) for b in rows],
        "any_stem_match": [b["gold_seen"] or b["foil_seen"] for b in rows],
        "gap_preserved": [
            int(b["g"]) - int(b["f"]) == int(b["ng"]) - int(b["nf"]) for b in rows
        ],
        "has_unit": [bool(b["suffix"]) for b in rows],
        "no_unit": [not b["suffix"] for b in rows],
    }
    if rows[0]["domain"] == "math":
        groups["strict_controls"] = [
            b["id"] not in {"high_school_mathematics:74", "high_school_mathematics:157"}
            for b in rows
        ]
    if rows[0]["domain"] == "science":
        groups.update(
            calculation=[b["id"] not in RECALL for b in rows],
            recall=[b["id"] in RECALL for b in rows],
        )
    for attr in ["field", "position", "width"]:
        for value in sorted({r[attr] for r in rows}):
            groups[attr + "_" + str(value)] = [r[attr] == value for r in rows]
    for value in sorted({r["id"].split(":")[0] for r in rows}):
        groups["subject_" + value] = [r["id"].split(":")[0] == value for r in rows]
    for name, group in groups.items():
        if any(group):
            yield name, np.array(group)


def analyse(names):
    tables = defaultdict(list)
    inputs = get(DATA / "indices.json")
    draws = get(DATA / "draws.json")
    records = get(DATA / "items.json")
    models = {m: raw(m) for m in names}
    assert [b["id"] for b in records] == [b["id"] for b in inputs["panels"]]
    for domain in DOMAINS:
        chosen = [j for j, r in enumerate(records) if r["domain"] == domain]
        rows = [records[j] for j in chosen]
        index = {
            k: np.array([inputs["panels"][j]["views"][k] for j in chosen])
            for k in VIEWS
        }
        w = bootstrap(rows)
        pooled = []
        for model, (s, runs, meta) in models.items():
            delta = {k: s[:, ix[:, 0]] - s[:, ix[:, 1]] for k, ix in index.items()}
            mat = np.stack(list(delta.values()), -1)
            samples = meta["samples"]
            tables["numerics"].append(
                {
                    "model": model,
                    "domain": domain,
                    "pairs": mat[0].size,
                    "different_sign": (np.sign(mat[0]) != np.sign(mat[-1])).sum(),
                    "opposite_strict": (mat[0] * mat[-1] < 0).sum(),
                    "native_ties": (mat[-1] == 0).sum(),
                    "single_agree_all_domains": sum(r["agree"] for r in samples),
                    "single_checks_all_domains": len(samples),
                    "reference_replay": meta["replayed"],
                }
            )
            base_state = None
            means = {}
            for arm in ARMS:
                sel = [i for i, x in enumerate(runs) if x[0] == arm]
                m = {k: v[sel] for k, v in delta.items()}
                rates, state = evaluate(m)
                if arm == "base":
                    base_state = state[0]
                rates["away_to_follow"] = ((base_state == 0) & (state == 1)).astype(
                    float
                )
                avg = {k: x.mean(0) for k, x in rates.items()}
                means[arm] = avg
                info = {"model": model, "domain": domain, "arm": arm}
                summary = {
                    **info,
                    "n": len(rows),
                    "fits": len(sel),
                    **{k: x.mean() for k, x in avg.items()},
                }
                for k in [
                    "net",
                    "switch",
                    "robust",
                    "clean",
                    "follow",
                    "away",
                    "excess",
                ]:
                    summary[k + "_min"] = rates[k].mean(1).min()
                    summary[k + "_max"] = rates[k].mean(1).max()
                tables["summary"].append(summary)
                for t, i in enumerate(sel):
                    tables["runs"].append(
                        {
                            **info,
                            "draw": runs[i][1],
                            "seed": runs[i][2],
                            **{k: x[t].mean() for k, x in rates.items()},
                        }
                    )
                for k, b in enumerate(rows):
                    tables["questions"].append(
                        {**info, "id": b["id"], **{z: x[k] for z, x in avg.items()}}
                    )
                for name, mask in slices(rows):
                    tables["slices"].append(
                        {
                            **info,
                            "group": name,
                            "n": int(mask.sum()),
                            **{k: x[mask].mean() for k, x in avg.items()},
                        }
                    )
                if arm in ("base", "balance", "penalty", "native"):
                    selected = {
                        k: avg[k]
                        for k in [
                            "clean",
                            "switch",
                            "away",
                            "follow",
                            "net",
                            "excess",
                            "control_switch",
                            "gold_harm",
                            "wrong_harm",
                            "robust",
                            "sentence_change",
                            "away_to_follow",
                        ]
                    }
                    for stat in intervals(w, selected):
                        tables["intervals"].append({**info, **stat})
                if domain == "gsm":
                    assert [p["id"] for p in inputs["pools"]] == [r["id"] for r in rows]
                    for k in BUDGETS:
                        vals = best(s[sel], rows, inputs["pools"], draws, k)
                        tables["best"].append(
                            {
                                "model": model,
                                "arm": arm,
                                "k": k,
                                **{key: y.mean() for key, y in vals.items()},
                            }
                        )
                        if arm in ("base", "penalty"):
                            for stat in intervals(
                                w,
                                {
                                    z: y
                                    for z, y in vals.items()
                                    if z.startswith("delta_")
                                    or z in ["clean", "gold", "wrong_draw", "neutral"]
                                },
                            ):
                                tables["best_intervals"].append(
                                    {"model": model, "arm": arm, "k": k, **stat}
                                )
            pooled.append(means["base"])
            for ref in ("base", "balance"):
                for ci in intervals(
                    w,
                    {
                        k: means["penalty"][k] - means[ref][k]
                        for k in [
                            "net",
                            "robust",
                            "switch",
                            "away",
                            "follow",
                            "clean",
                            "gap_change",
                            "gold",
                            "wrong",
                        ]
                    },
                ):
                    tables["effects"].append(
                        {"model": model, "domain": domain, "reference": ref, **ci}
                    )
            if names == MODELS:
                for level, ids in [
                    ("full", np.ones(len(rows), bool)),
                    (
                        "no_stem_match",
                        np.array(
                            [not (b["gold_seen"] or b["foil_seen"]) for b in rows]
                        ),
                    ),
                ]:
                    for i, src in enumerate(STATE):
                        for j, dst in enumerate(STATE):
                            selection = [
                                idx for idx, p in enumerate(runs) if p[0] == "penalty"
                            ]
                            full = codes(
                                delta["gold"][selection], delta["wrong"][selection]
                            )
                            count = ((base_state[ids] == i) & (full[:, ids] == j)).sum()
                            origin = (base_state[ids] == i).sum()
                            tables["transitions"].append(
                                {
                                    "domain": domain,
                                    "model": model,
                                    "subset": level,
                                    "before": src,
                                    "after": dst,
                                    "source_questions": origin,
                                    "n": count,
                                    "share": count / (9 * sum(ids)),
                                    "conditional": count / (9 * origin)
                                    if origin
                                    else "",
                                }
                            )
        if names == MODELS:
            pp = {k: np.mean([d[k] for d in pooled], 0) for k in ("excess", "net")}
            for ci in intervals(w, pp, True):
                tables["primary"].append({"domain": domain, **ci})
            for group, mask in [("full", np.ones(len(rows), bool)), *slices(rows)]:
                tables["pooled"].append(
                    {
                        "domain": domain,
                        "group": group,
                        "n": int(mask.sum()),
                        **{
                            k: np.mean([d[k][mask].mean() for d in pooled])
                            for k in pooled[0]
                        },
                    }
                )
    for row in tables["summary"]:
        if row["arm"] in ("base", "penalty", "balance"):
            print(
                row["model"],
                row["domain"],
                row["arm"],
                *(
                    f"{100 * row[k]:.1f}"
                    for k in [
                        "clean",
                        "away",
                        "follow",
                        "switch",
                        "control_switch",
                        "net",
                        "robust",
                        "sentence_switch",
                    ]
                ),
            )
    if names == MODELS:
        for k, v in tables.items():
            save_csv(k, v)
        print("Six primary endpoints", tables["primary"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=MODELS)
    opt = parser.parse_args()
    analyse((opt.only,) if opt.only else MODELS)
