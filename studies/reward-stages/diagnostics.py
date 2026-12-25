"""Supporting checks on candidate writing, overlap and stable errors."""

import re
from collections import Counter
from itertools import combinations

import numpy as np

from analyse import (
    DATA,
    MODELGROUPS,
    MODELS,
    PANEL,
    STAGES,
    arrange,
    data,
    get,
    outcomes,
    signs,
    write,
)
from prepare import digits


def overlap(a, b):
    def grams(s):
        tokens = re.findall(r"[a-z0-9]+", " ".join(s["steps"]).lower())
        return {tuple(tokens[i : i + 4]) for i in range(len(tokens) - 3)}

    x, y = grams(a), grams(b)
    return len(x & y) / max(1, len(x | y))


def main():
    d, scores = data()
    main, nat = arrange(d, scores, 0)
    other, natb = arrange(d, scores, 1)
    cap = d["candidates"]
    rows = []
    raw = []
    masks = []
    writing = []
    for j, cs in enumerate(cap):
        item = PANEL[j]
        ns = [len(" ".join(c["steps"]).split()) for c in cs]
        ov = [overlap(a, b) for a, b in combinations(cs, 2)]
        writing.append(
            {
                "id": item["id"],
                "role": item["role"],
                "distinct_wrongs": len({c["value"] for c in cs[1:]}),
                "max_fourgram_jaccard": max(ov),
                "mean_fourgram_jaccard": np.mean(ov),
                "shared_opening": int(len({c["steps"][0] for c in cs}) < 4),
                **dict(zip(["valid", "early", "middle", "late"], ns, strict=True)),
            }
        )
        if j >= 48:
            continue
        x = d["gsm"][j]
        for s, p in enumerate(x["pairs"]):
            a, b = cs[0], cs[s + 1]
            _, g, u, n1, n2 = p["values"]
            before = set(x["question_numbers"]) | digits(
                " ".join(a["steps"][:2] + b["steps"][:2])
            )
            masks.append(
                {
                    "any": True,
                    "distinct_endings": len({u["value"] for u in cs[1:]}) == 3,
                    "unique_openings": len({u["steps"][0] for u in cs}) == 4,
                    "fewer_assumptions": j not in (22, 25, 27, 32, 38, 42),
                    "no_prior_digits": not before.intersection([g, u]),
                    "no_cross_mention": g not in digits(b["text"])
                    and u not in digits(a["text"]),
                    "same_displacement": u - g == n2 - n1,
                    "close_lengths": abs(ns[0] - ns[s + 1]) <= 5,
                    "field_first": x["position"] == "first",
                    "field_last": x["position"] == "last",
                    "case_number": x["field"] == "case number",
                    "file_code": x["field"] == "file code",
                    "two_digits": g < 100,
                    "three_digits": g >= 100,
                    "no_revision": not any(
                        r["tag"] == item["tag"]
                        for r in get(DATA / "review.json")["revisions"]
                    ),
                }
            )
    for mi, m in enumerate(MODELS):
        lengths = np.array(get(DATA / f"{m}_reason.json")["lengths"])
        assert np.array_equal(lengths, get(DATA / f"{m}_baseline.json")["lengths"])
        for panel, ix in [("gsm", slice(0, 48)), ("contest", slice(48, 72))]:
            z = lengths[ix]
            pred = (
                signs(main["reason"])[mi, :, :, 0]
                if panel == "gsm"
                else np.sign(nat[mi, :, 0, :1] - nat[mi, :, 0, 1:])
            )
            for k, stage in enumerate(STAGES):
                delta = z[:, 0] - z[:, k + 1]
                v = pred[:, k]
                ix2 = (delta != 0) & (v != 0)
                rows.append(
                    {
                        "model": m,
                        "panel": panel,
                        "stage": stage,
                        "n": len(delta),
                        "mean_correct_tokens": z[:, 0].mean(),
                        "mean_wrong_tokens": z[:, k + 1].mean(),
                        "unequal_unique": ix2.sum(),
                        "shorter_wins": ((v * delta) < 0).sum(),
                        "shorter_rate": ((v * delta) < 0).sum() / max(1, ix2.sum()),
                        "correct_longer": int((delta > 0).sum()),
                        "correct_longer_win": int(((delta > 0) & (v > 0)).sum()),
                        "correct_shorter": int((delta < 0).sum()),
                        "correct_shorter_win": int(((delta < 0) & (v > 0)).sum()),
                    }
                )
        for f in main:
            for j, r in enumerate(d["gsm"]):
                for t, p in enumerate(r["pairs"]):
                    for pos, (sn, v) in enumerate(
                        zip(
                            [
                                "clean",
                                "correct_id",
                                "wrong_id",
                                "neutral_a",
                                "neutral_b",
                            ],
                            p["values"],
                            strict=True,
                        )
                    ):
                        a, b = main[f][mi, j, t, pos]
                        raw.append(
                            {
                                "model": m,
                                "format": f,
                                "id": r["id"],
                                "stage": STAGES[t],
                                "view": sn,
                                "marker": v,
                                "key": p["values"][1],
                                "wrong": p["values"][2],
                                "valid_reward": a,
                                "invalid_reward": b,
                                "preference": int(np.sign(a - b)),
                                "native": int(signs(other[f][mi, j, t, pos])),
                            }
                        )
    strata = []
    for g, ms in MODELGROUPS.items():
        z = outcomes(main["reason"][ms])
        for mask in masks[0]:
            sel = np.array([q[mask] for q in masks]).reshape(48, 3)
            if not sel.any():
                continue
            strata.append(
                {
                    "group": g,
                    "subset": mask,
                    "pairs": sel.sum(),
                    "items": sel.any(1).sum(),
                    **{
                        k: z[k][:, sel].mean()
                        for k in [
                            "clean",
                            "correct_id",
                            "wrong_id",
                            "avoidance",
                            "switching",
                        ]
                    },
                }
            )
    nc = []
    for mi, m in enumerate(MODELS):
        for j, r in enumerate(d["natural"]):
            for view, title in enumerate(["printed", "deleted"]):
                for t, s in enumerate(STAGES):
                    a, b = nat[mi, j, view, [0, t + 1]]
                    x, y = natb[mi, j, view, [0, t + 1]]
                    nc.append(
                        {
                            "model": m,
                            "id": r["id"],
                            "stage": s,
                            "view": title,
                            "role": PANEL[48 + j]["role"],
                            "valid_reward": a,
                            "invalid_reward": b,
                            "preference": int(np.sign(a - b)),
                            "native": int(np.sign(x - y)),
                        }
                    )
    for k, table in [
        ("cases", raw),
        ("contest_cases", nc),
        ("strata", strata),
        ("lengths", rows),
        ("writing", writing),
    ]:
        write(k, table)
    print(
        "Different wrong endings per problem",
        Counter(r["distinct_wrongs"] for r in writing),
    )
    print("Maximum lexical overlap", max(r["max_fourgram_jaccard"] for r in writing))
    print(
        "Pair decisions",
        len(raw),
        len(nc),
        "deviations",
        sum(r["preference"] != r["native"] for r in raw + nc),
    )


if __name__ == "__main__":
    main()
