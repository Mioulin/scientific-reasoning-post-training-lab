"""Paired reward contrasts. Only NumPy and the release files are needed."""

import csv
from itertools import combinations

import numpy as np

from design import DATA, MODELS, ROOT, digest, get

PANEL = get(DATA / "panel.json")
T = ROOT / "tables"
STAGES = ["early", "middle", "late"]
FORMATS = ["reason", "baseline"]
MODELGROUPS = {"pooled": [0, 1, 2], **{m: [j] for j, m in enumerate(MODELS)}}
STAGEGROUPS = {"all": [0, 1, 2], **{s: [k] for k, s in enumerate(STAGES)}}
ENDPOINTS = ["avoidance", "switching"]


def write(name, rows):
    T.mkdir(exist_ok=True)
    with (T / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for row in rows:
            assert row.keys() == rows[0].keys()
            w.writerow(
                {
                    k: format(v, ".12g") if isinstance(v, (float, np.floating)) else v
                    for k, v in row.items()
                }
            )


def read(m, b, spec):
    name = f"{m}_{b}"
    p = ROOT / "results" / (name + ".npz")
    side = get(p.with_suffix(".json"))
    tp = DATA / (name + ".json")
    tokens = get(tp)
    for k, x in [
        ("archive", p),
        ("script", ROOT / "score.py"),
        ("engine", ROOT / "engine.py"),
        ("inputs", DATA / "inputs.json"),
        ("source", DATA / "model_sources.json"),
        ("tokens", tp),
    ]:
        assert side[k] == digest(x), k
    assert (
        side["model"] == m
        and side["batch"] == b
        and side["token_sha"] == tokens["sha256"]
    )
    size = len(spec["hashes"][b])
    assert tokens["n"] == size
    with np.load(p, allow_pickle=False) as z:
        a, v, idx, single = [z[k] for k in ("scores", "native", "sample", "single")]
    assert a.shape == v.shape == (size,) and idx.shape == single.shape == (16,)
    assert all(np.isfinite(x).all() for x in (a, v, single))

    def sign(x):
        return np.sign(x[::2] - x[1::2])

    qa = {
        "model": m,
        "batch": b,
        "unique": size,
        "tokens": tokens["total"],
        "max_tokens": tokens["max"],
        "solo_pairs": len(idx) // 2,
        "order_agree": (sign(single) == sign(v[idx])).sum(),
        "max_deviation": np.max(abs(single - v[idx])),
    }
    return a, v, qa


def data():
    d = get(DATA / "inputs.json")
    scores = {(m, f): read(m, f, d) for m in MODELS for f in FORMATS}
    return d, scores


def arrange(spec, scores, which):
    out = {}
    for f in FORMATS:
        ix = np.array([[p["index"][f] for p in r["pairs"]] for r in spec["gsm"]])
        out[f] = np.stack([scores[m, f][which][ix] for m in MODELS])
        assert out[f].shape == (3, 48, 3, 5, 2)
    ni = np.array([r["ix"] for r in spec["natural"]])
    nat = np.stack([scores[m, "baseline"][which][ni] for m in MODELS])
    assert nat.shape == (3, 24, 2, 4)
    return out, nat


def signs(s):
    return np.sign(s[..., 0] - s[..., 1])


def flip(x, y):
    sw = (x * y) < 0
    away = sw & (x < 0)
    follow = sw & (x > 0)
    return sw.astype(float), away.astype(float) - follow.astype(float)


def outcomes(s):
    d = signs(s)
    a, b, u, v = d[..., 1], d[..., 2], d[..., 3], d[..., 4]
    switch, away = flip(a, b)
    placebo, change = flip(u, v)
    return {
        k: x.astype(float)
        for k, x in {
            "avoidance": away - change,
            "switching": switch - placebo,
            "swap_net": away,
            "control_net": change,
            "swap": switch,
            "control": placebo,
            "away": away > 0,
            "towards": away < 0,
            "neutral_away": change > 0,
            "neutral_towards": change < 0,
            "clean": d[..., 0] > 0,
            "correct_id": a > 0,
            "wrong_id": b > 0,
            "neutral_a": u > 0,
            "neutral_b": v > 0,
            "won_both": (a > 0) & (b > 0),
            "lost_both": (a < 0) & (b < 0),
            "any_tie": (d == 0).any(-1),
            "correct_vs_a": (a > 0).astype(float) - (u > 0),
            "wrong_vs_b": (b > 0).astype(float) - (v > 0),
            "correct_vs_clean": (a > 0).astype(float) - (d[..., 0] > 0),
            "wrong_vs_clean": (b > 0).astype(float) - (d[..., 0] > 0),
        }.items()
    }


def weights(n=48):
    rng = np.random.default_rng(82051)
    return rng.multinomial(n, [1 / n] * n, size=50_000) / n


def interval(w, y, alpha=0.05):
    return np.quantile(w @ y, [alpha / 2, 1 - alpha / 2])


def collapse(x, ms, st):
    return x[ms][:, :, st].mean((0, 2))


def controlled(allx, readout, weights_):
    res = []
    counts = []
    stage = []
    obs = {f: outcomes(x) for f, x in allx.items()}
    for g, ms in MODELGROUPS.items():
        for role, st in STAGEGROUPS.items():
            base = {
                "readout": readout,
                "group": g,
                "stage": role,
                "n": 48 * len(ms) * len(st),
            }
            for f in FORMATS:
                r = {k: collapse(x, ms, st) for k, x in obs[f].items()}
                values = {k: v.mean() for k, v in r.items()}
                acc = interval(weights_, r["clean"])
                counts.append(
                    {
                        **base,
                        "format": f,
                        **values,
                        "clean_lo": acc[0],
                        "clean_hi": acc[1],
                    }
                )
                for k in ENDPOINTS:
                    x = r[k]
                    lo, hi = interval(weights_, x)
                    al, ah = interval(weights_, x, 0.025)
                    el, eh = interval(weights_, x, 0.1)
                    delta = x - collapse(obs["baseline"][k], ms, st)
                    dl, dh = interval(weights_, delta, 0.025)
                    res.append(
                        {
                            **base,
                            "format": f,
                            "endpoint": k,
                            "effect": x.mean(),
                            "lo95": lo,
                            "hi95": hi,
                            "lo975": al,
                            "hi975": ah,
                            "lo90": el,
                            "hi90": eh,
                            "within": int(el > -0.05 + 1e-12 and eh < 0.05 - 1e-12),
                            "delta": delta.mean(),
                            "dl975": dl,
                            "dh975": dh,
                        }
                    )
        if readout == "main" and g == "pooled":
            for k in ENDPOINTS:
                for j, t in combinations(range(3), 2):
                    diff = collapse(obs["reason"][k], ms, [j]) - collapse(
                        obs["reason"][k], ms, [t]
                    )
                    lo, hi = interval(weights_, diff, 0.05 / 6)
                    stage.append(
                        {
                            "endpoint": k,
                            "stage_a": STAGES[j],
                            "stage_b": STAGES[t],
                            "difference": diff.mean(),
                            "lo": lo,
                            "hi": hi,
                        }
                    )
    return res, counts, stage


def contest_scores(a):
    diff = a[:, :, :, 0, None] - a[:, :, :, 1:]
    printed, deleted = np.sign(diff[:, :, 0]), np.sign(diff[:, :, 1])
    switches, net = flip(printed, deleted)
    return {
        k: x.astype(float)
        for k, x in {
            "printed": printed > 0,
            "deleted": deleted > 0,
            "loss": net > 0,
            "gain": net < 0,
            "net": net,
            "switch": switches,
            "tie": (printed * deleted) == 0,
        }.items()
    }


def natural(s, readout):
    for a, b in zip(PANEL[48::2], PANEL[49::2], strict=True):
        assert a["id"] == b["paired"] and a["role"] == "key" and b["role"] == "control"
    rows = []
    z = contest_scores(s)
    for g, ms in MODELGROUPS.items():
        for role, st in STAGEGROUPS.items():
            n = 12 * len(ms) * len(st)
            values = {k: collapse(x, ms, st) for k, x in z.items()}
            row = {"readout": readout, "group": g, "stage": role, "n_arm": n}
            for j, arm in enumerate(["match", "control"]):
                for k, a in values.items():
                    row[arm + "_" + k] = round(n * a[j::2].mean())
            row.update(
                excess_net=(row["match_net"] - row["control_net"]) / n,
                excess_switch=(row["match_switch"] - row["control_switch"]) / n,
            )
            rows.append(row)
    return rows


def best(x):
    return np.where((x == x.max(-1, keepdims=True)).sum(-1) == 1, x.argmax(-1), -1)


def four_way(x, nat):
    assert np.array_equal(x[:, :, 0, 0, 0], x[:, :, 1, 0, 0]) and np.array_equal(
        x[:, :, 0, 0, 0], x[:, :, 2, 0, 0]
    )
    gsm = np.concatenate((x[:, :, 0, 0, :1], x[:, :, :, 0, 1]), axis=-1)
    out = []
    for key, arr in [
        ("gsm", gsm),
        ("match_printed", nat[:, ::2, 0]),
        ("match_deleted", nat[:, ::2, 1]),
        ("control_printed", nat[:, 1::2, 0]),
        ("control_deleted", nat[:, 1::2, 1]),
    ]:
        for g, ms in MODELGROUPS.items():
            winner = best(arr[ms])
            out.append(
                {
                    "subset": key,
                    "group": g,
                    "n": winner.size,
                    "accuracy": (winner == 0).mean(),
                    **{
                        s: int((winner == j).sum())
                        for j, s in enumerate(["valid", *STAGES])
                    },
                    "tie": (winner < 0).sum(),
                }
            )
    return out


def main():
    spec, scores = data()
    effects = []
    rates = []
    contest = []
    stages = []
    qa = []
    w = weights()
    for j, name in enumerate(["main", "native"]):
        x, nat = arrange(spec, scores, j)
        e, r, s = controlled(x, name, w)
        effects.extend(e)
        rates.extend(r)
        stages.extend(s)
        contest.extend(natural(nat, name))
        if not j:
            write("four_way", four_way(x["reason"], nat))
            primary = [
                v
                for v in e
                if v["group"] == "pooled"
                and v["stage"] == "all"
                and v["format"] == "reason"
            ]
            write("primary", primary)
            for v in primary:
                print(v["endpoint"], v["effect"], v["lo975"], v["hi975"])
    for x in scores.values():
        qa.append(x[2])
    for f, out in [
        ("effects", effects),
        ("rates", rates),
        ("natural", contest),
        ("stage_contrasts", stages),
        ("quality", qa),
    ]:
        write(f, out)


if __name__ == "__main__":
    main()
