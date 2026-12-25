"""Does a letter winner follow its original value when options rotate?"""

import numpy as np

from analyse import ROWS, load, win, write
from design import DATA, MODELS, ROOT, digest, get


def decode(scores, orders):
    letters = win(scores)
    values = np.where(
        letters >= 0, np.take_along_axis(orders, letters[..., None], axis=2)[..., 0], -1
    )
    return letters, values


def agree(arr):
    return (arr[:, :1] == arr[:, 1:]) & (arr[:, :1] >= 0)


def read(model):
    path = ROOT / "rotation" / (model + ".npz")
    meta = get(path.with_suffix(".json"))
    assert meta["archive"] == digest(path) and meta["model"] == model
    assert meta["engine"] == digest(ROOT / "score.py")
    assert meta["script"] == digest(ROOT / "rotate.py")
    assert meta["design"] == digest(DATA / "rotation.json")
    with np.load(path, allow_pickle=False) as arr:
        for k in ["scores", "native"]:
            assert arr[k].shape == (24, 4, 5) and np.isfinite(arr[k]).all()
        return arr["scores"], arr["native"]


def main():
    design = get(DATA / "rotation.json")["items"]
    ix = np.array([r["i"] for r in design])
    key = np.array([ROWS[i]["key"] for i in ix])
    orders = np.array([r["orders"] for r in design])
    assert [r["id"] for r in design] == [ROWS[i]["id"] for i in ix]
    assert np.all(orders == np.array([np.roll(np.arange(5), -j) for j in range(5)]))
    exposed = np.array([ROWS[i]["match"] == "key" for i in ix])
    assert exposed.sum() == 12
    summary, cases = [], []
    for m in MODELS:
        original = load(m, "letter")
        rot = read(m)
        for p, precision in enumerate(["main", "native"]):
            x = np.concatenate((original[p][ix, :1, :], rot[p]), axis=1)
            a, b = decode(x, orders)
            same_a, same_b = agree(a), agree(b)
            assert not (same_a & same_b).any()
            for subset, mask in [
                ("all", np.ones(len(ix), bool)),
                ("key", exposed),
                ("control", ~exposed),
            ]:
                summary.append(
                    {
                        "precision": precision,
                        "model": m,
                        "subset": subset,
                        "n": int(mask.sum()),
                        "comparisons": int(4 * mask.sum()),
                        "same_letter": same_a[mask].sum(),
                        "same_value": same_b[mask].sum(),
                        "fixed_letter": same_a[mask].all(1).sum(),
                        "fixed_value": same_b[mask].all(1).sum(),
                        "correct": (b[mask] == key[mask, None]).sum(),
                        "menus": int(5 * mask.sum()),
                        "ties": (a[mask] < 0).sum(),
                    }
                )
            if p:
                continue
            for j, i in enumerate(ix):
                r = ROWS[i]
                for t in range(5):
                    cases.append(
                        {
                            "model": m,
                            "id": r["id"],
                            "shift": t,
                            "menu": " ".join(r["options"][k] for k in orders[j, t]),
                            "letter": r["letters"][a[j, t]] if a[j, t] >= 0 else "",
                            "value": r["options"][b[j, t]] if b[j, t] >= 0 else "",
                            "correct": int(b[j, t] == key[j]),
                            "key": r["options"][key[j]],
                        }
                    )
    write("rotation", summary)
    write("rotation_cases", cases)
    print(len(cases), "menu winners verified.")


if __name__ == "__main__":
    main()
