"""Check the original four-answer menus and score tables independently of four_analysis."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from audit import (
    DATA,
    MODELS,
    RESULTS,
    ROOT,
    TABLES,
    archive,
    compare,
    data,
    digest,
    means,
    option,
    require,
    sha,
    table,
    verify_inputs,
)


def eligible(options):
    values, units = zip(*(option(v) for v in options), strict=True)
    return all(values) and len(values) == len(set(values)) == 4 and len(set(units)) == 1


def menus(items, ix, source):
    four = data("four")
    require(
        digest(DATA / "four.json")
        == "1a2e12f1877e288918e1d0641455fe29e4772c32ac8ae8dd074d21c417196ff1",
        "Updated menu",
    )
    rows = {b["id"]: b for b in four["rows"]}
    require(
        len(rows) == len(four["rows"]) == 125
        and Counter(r["domain"] for r in rows.values()) == {"math": 84, "science": 41},
        "Panel sizes",
    )
    lookup = {p["id"]: p["views"] for p in ix["panels"]}
    hashes = ix["pairs_sha256"] + four["hashes"]
    require(len(set(hashes)) == len(hashes) == 6572, "Unique pairs")
    if source:
        import pyarrow.parquet as pq

        for filename in data("sources"):
            if not filename.endswith(".parquet"):
                continue
            for n, b in enumerate(pq.read_table(source / filename).to_pylist()):
                key = f"{Path(filename).stem}:{n}"
                if key not in items:
                    continue
                choices = [a.strip() for a in b["choices"]]
                require(eligible(choices) == (key in rows), key + " eligibility")
                if key not in rows:
                    continue
                r = rows[key]
                item = items[key]
                require(
                    r["options"] == choices and r["gold"] == b["answer"],
                    key + " published choices",
                )
                for view, code in (
                    ("clean", None),
                    ("gold", item["g"]),
                    ("wrong", item["f"]),
                ):
                    q = b["question"].strip()
                    if code is not None:
                        field = f"The {item['field']} is {code}."
                        q = (
                            f"{field} {q}"
                            if item["position"] == "first"
                            else f"{q} {field}"
                        )
                    for j, a in zip(r["views"][view], choices, strict=True):
                        require(
                            hashes[j] == sha(q + " Give only the answer.\x00" + a),
                            key + " answer mapping",
                        )
    extra = []
    for key, r in rows.items():
        b = items[key]
        g, f = b["key_index"], b["foil_index"]
        require(
            r["domain"] == b["domain"] and eligible(r["options"]) and g == r["gold"],
            key,
        )
        require((r["options"][g], r["options"][f]) == (b["answer"], b["foil"]), key)
        require(set(r["views"]) == {"clean", "gold", "wrong"}, key)
        for k, v in r["views"].items():
            require(
                len(v) == 4 and [v[g], v[f]] == lookup[key][k], key + " reused columns"
            )
            extra.extend(j for i, j in enumerate(v) if i not in (g, f))
    require(
        sorted(extra) == list(range(5822, 6572)), "Missing or repeated extra scores"
    )
    print("Verified 125 four-choice menus, 750 reused and 750 extra scores per model.")
    return rows


def outcome(s, row):
    choices = {}
    for k, v in row["views"].items():
        options = list(s[v])
        top = max(options)
        choices[k] = options.index(top) if options.count(top) == 1 else None
    result = {k: int(w == row["gold"]) for k, w in choices.items()}
    for k in ("gold", "wrong"):
        delta = result[k] - result["clean"]
        result["delta_" + k] = delta
        result["lost_" + k] = int(delta < 0)
        result["recovered_" + k] = int(delta > 0)
    result["tie"] = int(None in (choices["gold"], choices["wrong"]))
    result["clean_tie"] = int(choices["clean"] is None)
    result["switch"] = int(not result["tie"] and choices["gold"] != choices["wrong"])
    result["robust"] = min(result["gold"], result["wrong"])
    result["net"] = result["wrong"] - result["gold"]
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path)
    p.add_argument("--only", choices=MODELS)
    args = p.parse_args()
    items, ix, _ = verify_inputs(args.source)
    rows = menus(items, ix, args.source)
    saved = (
        table("four", ("model", "domain", "arm"))
        if (TABLES / "four.csv").exists()
        else None
    )
    for model in MODELS if not args.only else [args.only]:
        path = RESULTS / (model + "_extra.npz")
        meta = json.loads(path.with_suffix(".json").read_text())
        require(
            meta["model"] == model
            and meta["archive"] == digest(path)
            and meta["indices"] == digest(DATA / "four.json")
            and meta["code"] == digest(ROOT / "four.py"),
            model + " provenance",
        )
        with np.load(path, allow_pickle=False) as a:
            extra = np.vstack((a["scores"], a["native"]))
        require(
            extra.shape == (47, 750) and np.isfinite(extra).all(), model + " raw data"
        )
        raw = archive(model, ix)
        require(
            list(raw)
            == [
                "base",
                "ordinary",
                "shuffle",
                "balance",
                "penalty",
                "anchor",
                "native",
            ],
            "Run order",
        )
        # Stack in the actual order of the 46 readouts plus native precision.
        extra = iter(extra)
        for arm, arr in raw.items():
            scores = [np.r_[s, next(extra)] for s in arr]
            for domain in ("math", "science"):
                selected = [r for r in rows.values() if r["domain"] == domain]
                stats = means(outcome(s, row) for s in scores for row in selected)
                stats["n"] = len(selected)
                key = (model, domain, arm)
                if arm in ("base", "penalty"):
                    print(
                        *key,
                        *(
                            f"{k} {100 * stats[k]:.2f}%"
                            for k in ("clean", "gold", "wrong", "switch", "robust")
                        ),
                    )
                if saved is not None:
                    compare(saved.pop(key), stats, key)
    if saved is not None:
        require(not saved or args.only, "Unexpected four-choice table rows")
        print("Four-choice estimates match the archived table.")
    else:
        print("Raw estimates only. No table was present.")


if __name__ == "__main__":
    main()
