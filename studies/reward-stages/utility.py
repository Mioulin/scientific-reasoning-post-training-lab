"""Additional question-paired checks, including the influence of repeated wrong values."""

import numpy as np

from analyse import (
    MODELGROUPS,
    STAGES,
    arrange,
    best,
    data,
    interval,
    outcomes,
    signs,
    weights,
    write,
)


def summarise(w, g, tag, measure, values):
    assert values.shape == (48,)
    lo, hi = interval(w, values)
    return {
        "group": g,
        "stage": tag,
        "measure": measure,
        "estimate": values.mean(),
        "lo95": lo,
        "hi95": hi,
    }


def main():
    spec, raw = data()
    x, _ = arrange(spec, raw, 0)
    w = weights()
    out = []
    repeated = []
    count = []
    distinct = np.zeros((48, 3))
    for j, r in enumerate(spec["gsm"]):
        vals = [t["values"][2] for t in r["pairs"]]
        distinct[j] = [1 / (len(set(vals)) * vals.count(t)) for t in vals]
    assert np.allclose(distinct.sum(1), 1)
    work = x["reason"]
    z = outcomes(work)
    b = outcomes(x["baseline"])
    top = best(np.concatenate([work[:, :, 0, 0, :1], work[:, :, :, 0, 1]], axis=2))
    for g, ms in MODELGROUPS.items():
        out.append(summarise(w, g, "all", "four_way", (top[ms] == 0).mean(0)))
        for tag, stage in [
            ("all", [0, 1, 2]),
            *[(s, [j]) for j, s in enumerate(STAGES)],
        ]:

            def avg(v, ms=ms, stage=stage):
                return v[ms][:, :, stage].mean((0, 2))

            for measure, v in [
                ("clean", z["clean"]),
                ("digit_clean", b["clean"]),
                ("clean_minus_bare", z["clean"] - b["clean"]),
                ("correct_id_minus_clean", z["correct_vs_clean"]),
                ("wrong_id_minus_clean", z["wrong_vs_clean"]),
                ("correct_id_minus_a", z["correct_vs_a"]),
                ("wrong_id_minus_b", z["wrong_vs_b"]),
                ("neutral_mean", (z["neutral_a"] + z["neutral_b"]) / 2),
            ]:
                out.append(summarise(w, g, tag, measure, avg(v)))
        for term in ["avoidance", "switching", "clean"]:
            for f, m in [("reason", z), ("baseline", b)]:
                vals = (m[term][ms].mean(0) * distinct).sum(1)
                repeated.append({"format": f, **summarise(w, g, "all", term, vals)})
        for fmt, p in x.items():
            r = signs(p[ms])
            for j, name in enumerate(
                ["clean", "correct_id", "wrong_id", "neutral_a", "neutral_b"]
            ):
                a = r[:, :, :, j]
                count.append(
                    {
                        "group": g,
                        "format": fmt,
                        "view": name,
                        "n": a.size,
                        "correct": (a > 0).sum(),
                        "wrong": (a < 0).sum(),
                        "tied": (a == 0).sum(),
                    }
                )
    write("utility", out)
    write("equal_values", repeated)
    write("counts", count)


if __name__ == "__main__":
    main()
