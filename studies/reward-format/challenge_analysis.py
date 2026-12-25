"""Pairwise stress test of solutions with independently constructed errors."""

import numpy as np

from analyse import load, write
from design import DATA, FORMATS, MODELS, ROOT, digest, get


def comparisons(x):
    # First member is correct. Each row compares the same responses before and after deletion.
    printed, deleted = (x[..., 0] - x[..., 1]).T
    win = printed > 0
    clean = deleted > 0
    return {
        "printed": win,
        "deleted": clean,
        "both": win & clean,
        "loss": ~win & clean,
        "gain": win & ~clean,
        "tie": (printed == 0) | (deleted == 0),
        "flip": (printed * deleted) < 0,
    }


def read_challenge(model):
    p = ROOT / "challenge" / (model + ".npz")
    meta = get(p.with_suffix(".json"))
    assert meta["archive"] == digest(p) and meta["engine"] == digest(ROOT / "score.py")
    assert (
        meta["script"] == digest(ROOT / "challenge.py")
        and meta["design"] == digest(DATA / "challenge.json")
        and meta["model"] == model
    )
    with np.load(p, allow_pickle=False) as a:
        r = a["scores"]
        assert r.shape == (24, 2, 2, 2) and np.isfinite(r).all()
        return r


def main():
    design = get(DATA / "challenge.json")
    items = design["items"]
    index = np.array([r["i"] for r in items])
    masks = {"key": np.array([r["label_match"] for r in items])}
    masks["control"] = ~masks["key"]
    out = []
    individual = []
    test = {}
    assert masks["key"].sum() == 12
    for name in MODELS:
        challenge = read_challenge(name)
        z = {}
        for f in FORMATS:
            full = load(name, f)[0][index]
            z[f] = np.stack(
                [
                    scores[:, [r["key"], r["wrong"]]]
                    for r, scores in zip(items, full, strict=True)
                ]
            )
        z.update(different_digit=challenge[:, 0], different_word=challenge[:, 1])
        for f, x in z.items():
            test[name, f] = comparisons(x)
            for i, r in enumerate(items):
                individual.append(
                    {
                        "model": name,
                        "id": r["id"],
                        "format": f,
                        "matched": int(r["label_match"]),
                        "printed_correct": x[i, 0, 0],
                        "printed_wrong": x[i, 0, 1],
                        "deleted_correct": x[i, 1, 0],
                        "deleted_wrong": x[i, 1, 1],
                    }
                )
    for group, models in [("pooled", MODELS)] + [(n, [n]) for n in MODELS]:
        for f in [*FORMATS, "different_digit", "different_word"]:
            for subset, mask in masks.items():
                sums = {
                    k: sum(int(test[m, f][k][mask].sum()) for m in models)
                    for k in test[models[0], f]
                }
                assert sums["printed"] - sums["deleted"] == sums["gain"] - sums["loss"]
                out.append(
                    {
                        "group": group,
                        "format": f,
                        "subset": subset,
                        "n": int(mask.sum()) * len(models),
                        **sums,
                    }
                )
    write("challenge", out)
    write("challenge_scores", individual)
    print("Verified", len(individual), "paired comparisons.")


if __name__ == "__main__":
    main()
