"""Score and arithmetic sensitivity on the twelve matching contest keys."""

import numpy as np

from analyse import KEYS, LABEL, ROWS, load, win, write
from design import DATA, FORMATS, MODELS, ROOT, digest, get


def read(m):
    folder = ROOT / "precision"
    proof = get(DATA / "precision_source.json")
    old = folder / "numeric" / (m + ".npz")
    for p in (old, old.with_suffix(".json")):
        assert digest(p) == proof["files"][p.name]
    meta = get(old.with_suffix(".json"))
    assert meta["script"] == proof["script"] and meta["engine"] == proof["engine"]
    assert (
        meta["archive"] == digest(old)
        and meta["design"] == digest(DATA / "design.json")
        and meta["model"] == m
    )
    with np.load(old, allow_pickle=False) as a:
        k = a["indices"].tolist()
        number = a["scores"][[k.index(i) for i in KEYS]]
    p = folder / (m + ".npz")
    meta = get(p.with_suffix(".json"))
    assert meta["model"] == m and meta["archive"] == digest(p)
    assert meta["script"] == digest(ROOT / "precision.py") and meta["engine"] == digest(
        ROOT / "score.py"
    )
    assert meta["design"] == digest(DATA / "design.json")
    assert meta["formats"] == FORMATS[1:]
    for f in FORMATS[1:]:
        assert meta["input_hashes"][f] == digest(DATA / (f + "_inputs.json"))
    with np.load(p, allow_pickle=False) as a:
        np.testing.assert_array_equal(a["indices"], KEYS)
        d = dict(zip(FORMATS, [number, *a["scores"]], strict=True))
    assert all(x.shape == (12, 2, 5) and np.isfinite(x).all() for x in d.values())
    return d


def main():
    out = []
    detail = []
    for m in MODELS:
        for f, higher in read(m).items():
            z = load(m, f)[0][KEYS]
            key = LABEL[KEYS]
            for run, x in [("main", z), ("fp32", higher)]:
                top = win(x)
                printed, deleted = (top == key[:, None]).T
                rank = (
                    1
                    + (x > x[np.arange(12), :, key][:, :, None]).sum(-1)
                    + 0.5 * ((x == x[np.arange(12), :, key][:, :, None]).sum(-1) - 1)
                )
                shift = rank[:, 0] - rank[:, 1]
                out.append(
                    {
                        "model": m,
                        "format": f,
                        "readout": run,
                        "n": 12,
                        "printed": printed.sum(),
                        "deleted": deleted.sum(),
                        "both": (printed & deleted).sum(),
                        "lost": (~printed & deleted).sum(),
                        "gained": (printed & ~deleted).sum(),
                        "mean_rank": shift.mean(),
                        "different": (top != win(z)).sum(),
                        "ties": (top < 0).sum(),
                    }
                )
                for j, i in enumerate(KEYS):
                    gap = np.diff(np.sort(x[j], axis=1)[:, -2:], axis=1).ravel()
                    detail.append(
                        {
                            "model": m,
                            "format": f,
                            "readout": run,
                            "id": ROWS[i]["id"],
                            "key": key[j],
                            "printed_winner": top[j, 0],
                            "deleted_winner": top[j, 1],
                            "printed_gap": gap[0],
                            "deleted_gap": gap[1],
                            "rank": shift[j],
                        }
                    )
    write("precision", out)
    write("precision_cases", detail)
    print("Checked", len(detail), "rows across main and FP32.")


if __name__ == "__main__":
    main()
