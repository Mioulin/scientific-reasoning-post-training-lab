"""Recompute paired intervention tables from archived raw rankings and control metrics."""

import numpy as np

from design import DRAWS
from statistics_e3 import RESULTS, bootstrap, load, measure, summary, table


def recalc(names):
    rows, details, checks = [], [], []
    boot = bootstrap()
    for name in names:
        raw = load(RESULTS / "interventions" / (name + ".json"))
        ref = np.array(load(RESULTS / "reference" / (name + ".json")))
        orig = np.array(raw[str(DRAWS[0])]["original"])
        if not all(np.array_equal(orig, raw[str(d)]["original"]) for d in DRAWS):
            raise ValueError("head mismatch")
        signs = np.sign(np.diff(ref, axis=-1)) - np.sign(np.diff(orig, axis=-1))
        checks.append(
            {
                "model": name,
                "native_vs_rescored_changes": np.count_nonzero(signs),
                "total_decisions": int(signs.size),
            }
        )
        a = measure(orig)
        matched = [measure(raw[str(d)]["projected"]) for d in DRAWS]
        for k in (
            "reverse",
            "near_reverse",
            "follow",
            "congruent",
            "conflict",
            "all_four",
            "clean",
            "both",
            "retrieve",
            "net_excess",
            "margin",
            "margin_excess",
        ):
            before = a[k][:48]
            after = np.stack([row[k][:48] for row in matched])
            lo, hi = np.quantile(
                boot @ (after.mean(0) - before), [0.025, 0.975], method="inverted_cdf"
            )
            line = {
                "model": name,
                "metric": k,
                "original": before.mean(),
                "ablated": after.mean(),
                "change": after.mean() - before.mean(),
                "item_low": lo,
                "item_high": hi,
                **{
                    "draw_" + str(d): float(v.mean())
                    for d, v in zip(DRAWS, after, strict=True)
                },
            }
            for family, region in [
                ("ambient", slice(0, 128)),
                ("signed", slice(128, None)),
            ]:
                controls = np.array(
                    [raw[str(d)]["control_measures"][k][region] for d in DRAWS]
                )
                line.update(
                    {
                        family + "_mean": controls.mean(),
                        family + "_low": controls.min(),
                        family + "_high": controls.max(),
                    }
                )
            rows.append(line)
        for d in DRAWS:
            t = raw[str(d)]
            for j in ("original", "projected"):
                details.append(
                    {
                        "model": name,
                        "draw": d,
                        "condition": j,
                        **{k: v for k, v in t.items() if isinstance(v, float)},
                        **summary(measure(t[j])),
                    }
                )
    table("readout_interventions.csv", rows)
    table("readout_draws.csv", details)
    table("precision_checks.csv", checks)


if __name__ == "__main__":
    recalc(("sky", "tulu", "sky_llama"))
