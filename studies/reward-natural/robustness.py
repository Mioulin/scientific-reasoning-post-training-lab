"""Supplementary checks. Re-evaluate every key collision with FP32 activations."""

import numpy as np

from analyse import (
    GROUPS,
    IDX,
    MODELS,
    ROWS,
    contrast,
    evaluate,
    observations,
    scores,
    subset,
    weights,
    winner,
    write_csv,
)
from design import DATA, ROOT, digest, get


def fp32(name):
    src = ROOT / "precision" / (name + ".npz")
    d = get(src.with_suffix(".json"))
    assert (
        d["archive"] == digest(src)
        and d["model"] == name
        and d["script"] == digest(ROOT / "precision.py")
    )
    assert d["engine"] == digest(ROOT / "score.py") and d["design"] == digest(
        DATA / "design.json"
    )
    with np.load(src, allow_pickle=False) as f:
        ix = f["indices"].tolist()
        a = f["scores"]
    assert sorted(ix) == sorted(subset("contest", "key") + subset("aqua", "exposed"))
    assert a.shape == (19, 2, 5) and np.isfinite(a).all()
    return dict(zip(ix, a, strict=True))


def gap(a):
    return float(np.min(np.sort(a, axis=1)[:, -1] - np.sort(a, axis=1)[:, -2]))


def checks():
    ix = subset("contest", "exposed")
    opts = []
    sing = []
    risks = []
    for model in GROUPS:
        s, _, _ = scores(model)
        pred = get(ROOT / "results" / (model + ".json"))["samples"]
        for p, q in zip(pred[::2], pred[1::2], strict=True):
            assert p["index"] + 4 == q["index"]
            single = p["single"] - q["single"]
            batch = p["batch"] - q["batch"]
            sing.append(
                {
                    "model": model,
                    "id": ROWS[p["index"] // 10]["id"],
                    "view": "deleted" if p["index"] % 10 else "printed",
                    "single_gap": single,
                    "batch_gap": batch,
                    "agreement": int(np.sign(single) == np.sign(batch)),
                }
            )
        if model in MODELS:
            for i, f in fp32(model).items():
                r = ROWS[i]
                o = {
                    "model": model,
                    "id": r["id"],
                    "source": r["source"],
                    "match": r["match"],
                    "key": r["options"][r["key"]],
                }
                for n, v in (("main", s[i]), ("fp32", f)):
                    a, b = map(winner, v)
                    z = evaluate(r, v)
                    o[n + "_original"] = r["options"][a] if a >= 0 else "tie"
                    o[n + "_deleted"] = r["options"][b] if b >= 0 else "tie"
                    o[n + "_away"] = z["away"]
                    o[n + "_follow"] = z["follow"]
                    o[n + "_switch"] = z["switch"]
                    o[n + "_min_gap"] = gap(v)
                opts.append(o)
    for x in [MODELS, ["sky_qwen_letter"]]:
        mats = np.stack([scores(m)[0] for m in x])
        name = "pooled" if len(x) == 3 else x[0]
        for cutoff in [0, 0.05, 0.125, 0.25, 0.5]:
            for condition, items in [
                ("exposed", ix),
                ("control", [IDX[ROWS[i]["paired"]] for i in ix]),
            ]:
                z = [
                    evaluate(ROWS[i], a[i])
                    for a in mats
                    for i in items
                    if gap(a[i]) > cutoff
                ]
                risks.append(
                    {
                        "model": name,
                        "label": condition,
                        "min_gap": cutoff,
                        "total": len(items) * len(x),
                        "retained": len(z),
                        **{
                            k: sum(r[k] for r in z)
                            for k in ["switch", "away", "follow", "lost", "recovered"]
                        },
                    }
                )
    z = observations(np.stack([scores(m)[0] for m in MODELS]))
    same = [i for i in ix if ROWS[i]["label"] == ROWS[IDX[ROWS[i]["paired"]]]["label"]]
    comps = []
    for desc, indices in [
        ("exact_label", same),
        ("amc8", subset("amc8", "exposed")),
        ("gauss7", subset("gauss7", "exposed")),
    ]:
        for row in contrast(z, indices, weights(indices)):
            comps.append({"posthoc": desc, **row})
    write_csv("supplement", comps)
    write_csv("precision", opts)
    write_csv("margins", risks)
    write_csv("singletons", sing)
    print("Singleton pair agreement", sum(t["agreement"] for t in sing), "/", len(sing))
    for group in ["contest", "aqua"]:
        part = [o for o in opts if (o["source"] == "aqua") == (group == "aqua")]
        print(
            group,
            len(part),
            "events (main,FP32)",
            [sum(r[k + "_away"] for r in part) for k in ("main", "fp32")],
        )
        print(
            "Differing decisions",
            [
                (r["id"], r["model"], view, r["main_" + view], r["fp32_" + view])
                for r in part
                for view in ("original", "deleted")
                if r["main_" + view] != r["fp32_" + view]
            ],
        )


if __name__ == "__main__":
    checks()
