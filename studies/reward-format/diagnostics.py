"""Secondary format checks. No extra training or re-ranking."""

import numpy as np

from analyse import (
    CONTEST,
    CONTROL,
    DATA,
    EXPOSED,
    FORMATS,
    GROUPS,
    LABEL,
    MODELS,
    ROWS,
    aggregate,
    interval,
    load,
    metrics,
    weight,
    win,
    write,
)
from design import get


def main():
    lengths = {m: get(DATA / (m + "_tokens.json")) for m in MODELS}
    sec = []
    sizes = []
    raw = {(m, f): load(m, f)[0] for m in MODELS for f in FORMATS}
    data = {k: metrics(s) for k, s in raw.items()}
    common = np.ones(len(ROWS), bool)
    for m in MODELS:
        for f in FORMATS:
            counts = np.array(lengths[m][f]["response_counts"])
            equal = counts.max(1) == counts.min(1)
            common &= equal
            top = win(raw[m, f])[CONTEST, 0]
            selected = counts[CONTEST, np.maximum(top, 0)]
            sizes.append(
                {
                    "model": m,
                    "format": f,
                    "equal_contest": int(equal[CONTEST].sum()),
                    "equal_pairs": int((equal[EXPOSED] & equal[CONTROL]).sum()),
                    "mean_key": counts[CONTEST, LABEL[CONTEST]].mean(),
                    "mean_menu": counts[CONTEST].mean(),
                    "mean_top": selected[top >= 0].mean(),
                    "valid_winners": int((top >= 0).sum()),
                }
            )
    subsets = {
        "all_lengths_equal": common[EXPOSED] & common[CONTROL],
        "same_question_number": np.array(
            [
                ROWS[i]["label"] == ROWS[j]["label"]
                for i, j in zip(EXPOSED, CONTROL, strict=True)
            ]
        ),
        "no_earlier_overlap": np.array([not ROWS[i]["body_repeat"] for i in EXPOSED]),
        "amc8": np.array([ROWS[i]["source"] == "amc8" for i in EXPOSED]),
        "gauss7": np.array([ROWS[i]["source"] == "gauss7" for i in EXPOSED]),
    }
    print("Supplementary strata", [(k, int(a.sum())) for k, a in subsets.items()])
    z = aggregate(data, MODELS)
    for tag, sel in subsets.items():
        if not sel.any():
            continue
        for f in FORMATS:
            a, b = EXPOSED[sel], CONTROL[sel]
            sec.append(
                {
                    "stratum": tag,
                    "format": f,
                    "n": len(a),
                    "rank": np.mean(z[f]["rank"][a] - z[f]["rank"][b]),
                    "switch": np.mean(z[f]["switch"][a] - z[f]["switch"][b]),
                    "match_accuracy": z[f]["printed"][a].mean(),
                    "control_accuracy": z[f]["printed"][b].mean(),
                }
            )
    w = weight(EXPOSED)
    alt = []
    for group, ms in GROUPS.items():
        z = aggregate(data, ms)
        for f in FORMATS:
            for event in ["away", "follow", "lost", "gained", "wrong_switch"]:
                a = z[f][event][EXPOSED]
                b = z[f][event][CONTROL]
                lo, hi = interval(w, a - b)
                alt.append(
                    {
                        "group": group,
                        "format": f,
                        "event": event,
                        "match": a.mean(),
                        "control": b.mean(),
                        "excess": (a - b).mean(),
                        "lo95": lo,
                        "hi95": hi,
                    }
                )
    write("strata", sec)
    write("lengths", sizes)
    write("directions", alt)


if __name__ == "__main__":
    main()
