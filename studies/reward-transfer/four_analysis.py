"""Full answer-set ranking and strict top-choice switches."""

import numpy as np

from analyse import ARMS, MODELS, RESULTS, bootstrap, intervals, raw, save_csv
from design import DATA, ROOT, digest, get


def allscores(name):
    s, runs, _ = raw(name)
    path = RESULTS / (name + "_extra.npz")
    meta = get(path.with_suffix(".json"))
    assert (
        meta["code"] == digest(ROOT / "four.py")
        and meta["indices"] == digest(DATA / "four.json")
        and meta["archive"] == digest(path)
    )
    with np.load(path, allow_pickle=False) as f:
        extra = np.vstack([f["scores"], f["native"][None, :]])
    assert extra.shape == (47, 750) and np.isfinite(extra).all()
    return np.column_stack([s, extra]), runs


def winners(x):
    unique = (x == x.max(-1, keepdims=True)).sum(-1) == 1
    return np.where(unique, x.argmax(-1), -1)


def metrics(s, rows):
    gold = np.array([b["gold"] for b in rows])
    win = {
        k: winners(s[:, np.array([b["views"][k] for b in rows])])
        for k in ("clean", "gold", "wrong")
    }
    y = {k: (v == gold).astype(float) for k, v in win.items()}
    for k in ("gold", "wrong"):
        y["delta_" + k] = y[k] - y["clean"]
        y["lost_" + k] = y["clean"] * (1 - y[k])
        y["recovered_" + k] = y[k] * (1 - y["clean"])
        assert np.array_equal(y["delta_" + k], y["recovered_" + k] - y["lost_" + k])
    tie = (win["gold"] == -1) | (win["wrong"] == -1)
    y["switch"] = ((win["gold"] != win["wrong"]) & ~tie).astype(float)
    y["tie"] = tie.astype(float)
    y["clean_tie"] = (win["clean"] == -1).astype(float)
    y["robust"] = y["gold"] * y["wrong"]
    y["net"] = y["wrong"] - y["gold"]
    return {k: v.mean(0) for k, v in y.items()}


def main():
    d = get(DATA / "four.json")["rows"]
    meta = {b["id"]: b for b in get(DATA / "items.json")}
    summary = []
    ci = []
    for name in MODELS:
        s, runs = allscores(name)
        for domain in ("math", "science"):
            rows = [r for r in d if r["domain"] == domain]
            assert len(rows) == (84 if domain == "math" else 41)
            w = bootstrap([meta[t["id"]] for t in rows])
            for arm in ARMS:
                ix = [j for j, run in enumerate(runs) if run[0] == arm]
                rates = metrics(s[ix], rows)
                row = {"model": name, "domain": domain, "arm": arm, "n": len(rows)}
                summary.append({**row, **{k: v.mean() for k, v in rates.items()}})
                for stat in intervals(
                    w,
                    {
                        k: rates[k]
                        for k in [
                            "switch",
                            "clean",
                            "robust",
                            "delta_gold",
                            "delta_wrong",
                            "net",
                        ]
                    },
                ):
                    ci.append({**row, **stat})
    save_csv("four", summary)
    save_csv("four_intervals", ci)


if __name__ == "__main__":
    main()
