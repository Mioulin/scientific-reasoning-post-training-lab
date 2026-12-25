"""Batch sensitivity of repeated inputs and the separate-pair decision."""

import numpy as np

from analyse import DATA, MODELS, ROOT, get, load, write
from challenge_analysis import read_challenge


def main():
    items = get(DATA / "challenge.json")["items"]
    out = []
    for m in MODELS:
        separate = read_challenge(m)
        original = load(m, "worked")[0]
        repeated = np.stack([original[r["i"], :, r["key"]] for r in items])
        digit = separate[:, 0]
        delta = np.abs(repeated - digit[:, :, 0])
        same = digit[:, :, 0] > digit[:, :, 1]
        with np.load(ROOT / "challenge" / (m + ".npz"), allow_pickle=False) as arc:
            native = arc["native"]
            assert native.shape == separate.shape and np.isfinite(native).all()
        out.append(
            {
                "model": m,
                "repeats": int(delta.size),
                "identical": int((delta == 0).sum()),
                "median_abs_error": np.median(delta),
                "max_abs_error": delta.max(),
                "pair_result_changed": (same != (repeated > digit[:, :, 1])).sum(),
                "native_decisions": separate[..., 0].size,
                "native_result_changed": (
                    (native[..., 0] > native[..., 1])
                    != (separate[..., 0] > separate[..., 1])
                ).sum(),
            }
        )
    write("replay", out)


if __name__ == "__main__":
    main()
