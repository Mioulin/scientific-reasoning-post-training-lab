"""Supplementary field-position experiment. Keep the original intervention assignment intact."""

import numpy as np

from analyse import (
    DATA,
    MODELGROUPS,
    MODELS,
    ROOT,
    STAGEGROUPS,
    arrange,
    data,
    digest,
    get,
    interval,
    outcomes,
    signs,
    weights,
    write,
)


def opposite(m):
    batch = "opposite"
    path = ROOT / "position" / f"{m}_{batch}.npz"
    side = get(path.with_suffix(".json"))
    tok = DATA / f"{m}_{batch}.json"
    for k, p in [
        ("inputs", DATA / "inputs.json"),
        ("crossover", DATA / "opposite.json"),
        ("tokens", tok),
        ("archive", path),
        ("source", DATA / "model_sources.json"),
        ("engine", ROOT / "engine.py"),
        ("script", ROOT / "position.py"),
    ]:
        assert digest(p) == side[k]
    d = get(DATA / "opposite.json")
    assert (
        side["model"] == m
        and side["batch"] == batch
        and side["token_sha"] == get(tok)["sha256"]
    )
    ix = np.asarray(d["index"])
    assert ix.shape == (48, 3, 4, 2) and np.array_equal(
        np.unique(ix), np.arange(len(d["hashes"]))
    )
    with np.load(path, allow_pickle=False) as z:
        a, b, idx, solo = (z[k] for k in ("scores", "native", "sample", "single"))
    assert (
        a.shape == b.shape == (get(tok)["n"],)
        and np.isfinite(a).all()
        and np.isfinite(b).all()
    )

    def cmp(s):
        return np.sign(s[::2] - s[1::2])

    return a[ix], b[ix], int((cmp(b[idx]) == cmp(solo)).sum())


def by_location(spec, raw, which):
    main = arrange(spec, raw, which)[0]["reason"]
    other = np.stack([opposite(m)[which] for m in MODELS])
    changed = np.concatenate((main[:, :, :, :1, :], other), axis=3)
    first = np.array([r["position"] == "first" for r in spec["gsm"]])[
        None, :, None, None, None
    ]
    return np.where(first, main, changed), np.where(first, changed, main)


def main():
    spec, raw = data()
    labels = np.array([r["position"] for r in spec["gsm"]])
    counts = []
    effects = []
    cases = []
    for prec, name in enumerate(["main", "native"]):
        first, last = by_location(spec, raw, prec)
        a, b = outcomes(first), outcomes(last)
        for sample in ["all", "first", "last"]:
            use = np.ones(48, bool) if sample == "all" else labels == sample
            w = weights(int(use.sum()))
            for g, ms in MODELGROUPS.items():
                for stage, st in STAGEGROUPS.items():
                    if sample != "all" and (prec or stage != "all"):
                        continue

                    def means(m, ms=ms, st=st, use=use):
                        return m[ms][:, use][:, :, st].mean((0, 2))

                    info = {
                        "readout": name,
                        "initial": sample,
                        "group": g,
                        "stage": stage,
                        "n_per_position": int(use.sum()) * len(ms) * len(st),
                    }
                    for tag, z in [("first", a), ("last", b)]:
                        counts.append(
                            {
                                **info,
                                "position": tag,
                                **{k: means(val).mean() for k, val in z.items()},
                            }
                        )
                    for k in ["avoidance", "switching", "correct_id", "wrong_id"]:
                        u, v = means(a[k]), means(b[k])
                        row = {**info, "metric": k}
                        for key, y in [
                            ("first", u),
                            ("last", v),
                            ("change", v - u),
                            ("mean", (u + v) / 2),
                        ]:
                            lo, hi = interval(w, y)
                            row.update(
                                {key: y.mean(), key + "_lo": lo, key + "_hi": hi}
                            )
                        effects.append(row)
        if not prec:
            for j, r in enumerate(spec["gsm"]):
                for mi, m in enumerate(MODELS):
                    for stage in range(3):
                        for t, tag in enumerate(
                            ["correct_id", "wrong_id", "neutral_a", "neutral_b"], 1
                        ):
                            x = first[mi, j, stage, t]
                            y = last[mi, j, stage, t]
                            cases.append(
                                {
                                    "id": r["id"],
                                    "model": m,
                                    "stage": ["early", "middle", "late"][stage],
                                    "view": tag,
                                    "initial": labels[j],
                                    "marker": r["pairs"][stage]["values"][t],
                                    "first_correct_score": x[0],
                                    "first_error_score": x[1],
                                    "last_correct_score": y[0],
                                    "last_error_score": y[1],
                                    "first_pref": int(signs(x)),
                                    "last_pref": int(signs(y)),
                                }
                            )
    write("position_cases", cases)
    write("position_rates", counts)
    write("position_effects", effects)
    for m in MODELS:
        print("Opposite position singleton checks", m, opposite(m)[2], "/ 8")
    for r in effects:
        if (
            r["initial"] == "all"
            and r["readout"] == "main"
            and r["group"] == "pooled"
            and r["stage"] == "all"
        ):
            print(
                r["metric"],
                r["first"],
                r["last"],
                r["change"],
                r["change_lo"],
                r["change_hi"],
            )


if __name__ == "__main__":
    main()
