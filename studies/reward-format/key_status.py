"""Descriptive decomposition by whether the number matches a key or a distractor."""

import numpy as np

from analyse import (
    CONTROL,
    EXPOSED,
    FORMATS,
    GROUPS,
    KEYS,
    MODELS,
    load,
    metrics,
    write,
)


def main():
    target_is_key = np.isin(EXPOSED, KEYS)
    out = []
    data = {(m, f): metrics(load(m, f)[0]) for m in MODELS for f in FORMATS}
    for name, group in GROUPS.items():
        for f in FORMATS:
            for tag, mask in [("key", target_is_key), ("distractor", ~target_is_key)]:
                n = int(mask.sum()) * len(group)
                rec = {"group": name, "format": f, "role": tag, "n": n}
                for arm, rows in [("match", EXPOSED[mask]), ("control", CONTROL[mask])]:
                    for metric in [
                        "rank",
                        "switch",
                        "away",
                        "follow",
                        "printed",
                        "deleted",
                        "both",
                        "lost",
                        "gained",
                        "wrong_switch",
                        "tie",
                    ]:
                        s = sum(data[m, f][metric][rows].sum() for m in group)
                        rec[arm + "_" + metric] = s / n if metric == "rank" else int(s)
                    assert (
                        rec[arm + "_printed"] - rec[arm + "_deleted"]
                        == rec[arm + "_gained"] - rec[arm + "_lost"]
                    )
                rec["excess_rank"] = rec["match_rank"] - rec["control_rank"]
                rec["excess_switch"] = (rec["match_switch"] - rec["control_switch"]) / n
                out.append(rec)
    write("key_status", out)


if __name__ == "__main__":
    main()
