"""A paired decomposition of the exact-ID rankings on the same two candidates."""

import numpy as np

from analyse import aligned, load, metrics, writecsv
from design import LEARN, MODELS, read


def main():
    data = read()
    v = [t["views"] for t in data["test"]]
    out = []
    for name in MODELS:
        s, r, _, _ = load(name, data)
        for arm in ["base", *LEARN]:
            idx = [i for i, rec in enumerate(r) if rec["arm"] == arm]
            d = aligned(s[idx], v)
            a, b = d["x"] * [1, -1], d["y"] * [1, -1]
            centre = (a + b) / 2
            half = abs(a - b) / 2
            m, _ = metrics(d)
            assert np.array_equal((centre > half).all(-1), m["complete"])
            assert np.array_equal((abs(centre) <= half).mean(-1), m["instability"])
            out.append(
                {
                    "model": name,
                    "arm": arm,
                    "centre": centre.mean(),
                    "half_swing": half.mean(),
                    "swing_mse": ((a - b) ** 2).mean(),
                    "correct_both": (centre > half).mean(),
                    "wrong_both": (centre < -half).mean(),
                    "unstable": (abs(centre) <= half).mean(),
                    "train_mse_start": np.mean(
                        [r[i]["curve"][0]["invariance_mse"] for i in idx]
                    )
                    if arm != "base"
                    else "",
                    "train_mse_end": np.mean(
                        [r[i]["curve"][-1]["invariance_mse"] for i in idx]
                    )
                    if arm != "base"
                    else "",
                }
            )
    writecsv("margins", out)


if __name__ == "__main__":
    main()
