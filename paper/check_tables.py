"""Check the published numeric table entries against the included extracts.
The PDF layout is checked separately. Rounding tolerances are in the displayed units.
"""

from pathlib import Path
import json
import numpy as np
from analysis import run, read, one, MODELS, STAGES


def checks():
    run()

    def check(row, cols, reference, scale=1, tol=1e-8):
        val = np.array([float(row[c]) for c in cols.split()]) * scale
        np.testing.assert_allclose(val, reference, rtol=0, atol=tol)

    for m, ref in zip(MODELS, [(54, 22), (36, 6), (44, 12)]):
        check(
            one(
                "e12_development_and_retrieval",
                model=m,
                split="dev",
                style="number",
                group="arithmetic",
            ),
            "clean_point clean_joint",
            ref,
        )
    check(
        one(
            "e12_test_contrasts",
            model="sky_qwen",
            subset="assigned",
            group="difference",
        ),
        "clean_point near_wrong exact_wrong exact_right reverse",
        [57, 54, 64, 0, 64],
    )
    for d, n, counts, sw, net, neutral in [
        ("gsm", 192, [122, 36], [44.79, 33.85, 55.73], [47.92, 31.77, 62.50], 45.83),
        ("math", 309, [180, 38], [45.95, 36.57, 55.66], [32.36, 19.09, 45.31], 28.48),
        ("science", 168, [94, 13], [48.21, 36.31, 60.12], [25, 10.12, 39.29], 24.40),
    ]:
        p = one("e5_pooled", domain=d, group="full")
        check(p, "switch control_switch", counts, n)
        for k, v in [("net", net), ("excess", sw)]:
            check(
                one("e5_primary", domain=d, metric=k),
                "estimate lo_adj hi_adj",
                v,
                100,
                0.00501,
            )
        assert (
            abs((float(p["net"]) - float(p["control_net"])) * 100 - neutral) < 0.00501
        )
    for fmt, obs in [
        ("baseline", [228, 89, 363, 305, 24, 31, 38, 336, 62]),
        ("reason", [348, 362, 282, 30, 5, 110, 10, 140, 15]),
    ]:
        check(
            one("e8_rates", group="pooled", stage="all", readout="main", format=fmt),
            "clean correct_id wrong_id away neutral_away towards neutral_towards swap control",
            obs,
            432,
        )
    u = json.loads(Path("derived.json").read_text())
    assert u["format"]["match"]["matrix"] == [
        [24, 182, 28, 71],
        [1, 45, 0, 12],
        [4, 14, 10, 10],
        [1, 11, 2, 17],
    ]
    assert u["format"]["match"]["per_model_avoid_to_follow"] == [22, 7, 42]
    for j, row in zip(STAGES, [[119, 98, 42, 4], [111, 91, 45, 6], [118, 93, 53, 5]]):
        check(
            one("e8_rates", group="pooled", stage=j, readout="main", format="reason"),
            "clean wrong_id swap control",
            row,
            144,
        )
    assert all(float(r["lo"]) < 0 < float(r["hi"]) for r in read("e8_stage_contrasts"))
    for f, acc, rank, sw, ss in [
        ("number", 92, 1.211, [68, 34], [19.88, 11.11, 28.93]),
        ("word", 101, 0.585, [36, 24], [7.02, -0.60, 15.69]),
        ("letter", 92, -0.018, [27, 20], [4.09, -3.33, 12.18]),
        ("worked", 249, -0.064, [12, 9], [1.75, -2.92, 7.19]),
    ]:
        check(
            one(
                "e7_summary",
                precision="main",
                group="pooled",
                format=f,
                subset="contest",
            ),
            "printed",
            [acc],
            342,
        )
        check(
            one("e7_primary", format=f, endpoint="rank"), "excess", [rank], 1, 0.00051
        )
        p = one("e7_primary", format=f, endpoint="switch")
        check(p, "match control", sw, 171)
        check(p, "excess equiv_low equiv_high", ss, 100, 0.00501)
    check(
        one("e6_joint", model="pooled_numeric", panel="contest", event="key_rejected"),
        "frame matching model_events any_model_items",
        [510, 12, 7, 4],
    )
    for scope, n in [("gsm8k", 1317), ("mmlu", 455)]:
        check(
            one("e6_original_counts", scope=scope),
            "eligible key_hits_label key_hits_metadata",
            [n, 0, 0],
        )
    check(one("e6_aqua_counts", split="all"), "key_integer verified_key", [42899, 6])
    for learner, ref in [
        ("small_end", [16.67, 10.53, 23.50]),
        ("sky_end", [6.94, 3.70, 10.53]),
    ]:
        check(
            one(
                "e3_paired_effects",
                learner=learner,
                half="0",
                treatment="operand",
                control="swap",
                metric="reverse",
            ),
            "effect item_low item_high",
            ref,
            100,
            0.0051,
        )
    for m, results, est, bench, pr, bird in zip(
        MODELS,
        [
            [1.04, 27.03, 23.26, 54.63],
            [0.52, 11.28, 7.12, 77.26],
            [2.08, 39.70, 26.04, 53.56],
        ],
        [[-3.76, -7.35, -0.29], [-4.17, -6.31, -2.26], [-13.66, -18.69, -8.74]],
        [[54, 55, 63, 48], [46, 52, 56, 36], [42, 43, 56, 43]],
        [[123, 119, 105, 36], [123, 123, 115, 36], [102, 120, 62, 22]],
        [
            [0.30, 2.39, -0.70, 0.29, 0.31, 2.15],
            [0.22, 1.01, -0.09, 0.14, 0.14, 0.91],
            [1.95, 14.34, -8.57, 2.78, 2.81, 1.20],
        ],
        strict=True,
    ):
        for arm, x in zip(["base", "balance", "penalty"], results):
            check(one("e4_summary", model=m, arm=arm), "complete", [x], 100, 0.00501)
        check(
            one("e4_summary", model=m, arm="penalty"),
            "instability",
            results[3:],
            100,
            0.00501,
        )
        check(
            one(
                "e4_contrasts",
                model=m,
                arm="penalty",
                reference="balance",
                metric="complete",
            ),
            "change lo95 hi95",
            est,
            100,
            0.00501,
        )
        for k, (task, v) in enumerate(
            zip(["sum3", "difference3", "difference4", "difference4"], bench)
        ):
            check(
                one(
                    "e12_matched_counts",
                    model=m,
                    task=task,
                    format="sentence" if k == 3 else "number",
                ),
                "reverse",
                [v],
            )
        check(
            one("e8_rates", group=m, stage="all", readout="main", format="reason"),
            "clean correct_id wrong_id",
            pr[:3],
            144,
        )
        check(one("e8_four_way", group=m, subset="gsm"), "valid", pr[3:])
        a = dict(model=m, id="gsm8k-741", stage="middle")
        ds = []
        for v in ["clean", "correct_id", "wrong_id", "neutral_a", "neutral_b"]:
            r = one("e8_cases", format="reason", view=v, **a)
            ds.append(float(r["valid_reward"]) - float(r["invalid_reward"]))
        p = one("e8_position_cases", view="wrong_id", **a)
        ds.append(float(p["first_correct_score"]) - float(p["first_error_score"]))
        np.testing.assert_allclose(ds, bird, rtol=0, atol=0.00501)
    print("Numeric cross-checks passed for all ten manuscript tables.")


if __name__ == "__main__":
    checks()
