"""Descriptive stress test after inspecting differences between batch and singleton scoring."""

import numpy as np

from analyse import load, writecsv
from design import LEARN, MODELS, read


def main():
    d = read()
    ix = np.array([[b["views"][k] for k in ("x", "y")] for b in d["test"]])
    rows = []
    for name in MODELS:
        s, r, _, _ = load(name, d)
        for arm in ("base", *LEARN):
            fits = [i for i, run in enumerate(r) if run["arm"] == arm]
            a = s[fits][:, ix]
            first, second = (a[..., 0] - a[..., 1]).transpose(2, 0, 1, 3)
            # Keep all questions in the denominator, allowing uncertain decisions to be stable.
            for eps in (0.0, 0.05, 0.1, 0.2, 0.32, 0.5, 1.0):
                away = ((first < -eps) & (second > eps)).mean((1, 2))
                towards = ((first > eps) & (second < -eps)).mean((1, 2))
                both = away + towards
                rows.append(
                    {
                        "model": name,
                        "arm": arm,
                        "threshold": eps,
                        "away": away.mean(),
                        "towards": towards.mean(),
                        "switch": both.mean(),
                        "min_fit": both.min(),
                    }
                )
        print(name)
        for eps in (0.1, 0.32, 0.5):
            ff = [z for z in rows if z["model"] == name and z["threshold"] == eps]
            print(
                eps,
                "min learned, primary",
                min(z["min_fit"] for z in ff[1:]),
                next(z["switch"] for z in ff if z["arm"] == "penalty"),
            )
    writecsv("stress", rows)


if __name__ == "__main__":
    main()
