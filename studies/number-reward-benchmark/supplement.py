"""Tables and numerical audit for the exploratory extensions, offline only."""

import json

from analyze import audit
from lock import ROOT
from matched import ARMS
from matched_stats import DEST, read
from render import MODEL_IDS
from report import TITLES, emit_table, write
from sentence import STORE, replay


def load_file(path):
    return json.loads(path.read_text())


def metrics(root, name):
    path = root / name
    d = read(path)
    meta = load_file(path / "manifest.json")
    checks = [v for s in meta["sections"].values() for v in s["checks"]]
    return d, sum(int(c["same_sign"]) for c in checks), len(checks)


def comparison(t):
    a, b = t["interval"]
    return f"{100 * t['delta']:+.2f} [{100 * a:+.2f}, {100 * b:+.2f}]"


def precision():
    a = ROOT / "results/sky_qwen"
    b = ROOT / "precision_fp32/sky_qwen"
    rows = []
    first, second = audit(a), audit(b)
    u, v = (load_file(path / "scores.json") for path in (a, b))
    total = 0
    for section, blocks in u.items():
        for key, block in blocks.items():
            for view, questions in block.items():
                for j, (x, y) in enumerate(questions):
                    l, r = v[section][key][view][j]
                    total += 1
                    if (x > y) - (x < y) != (l > r) - (l < r):
                        rows.append(
                            {
                                "section": section,
                                "block": key,
                                "view": view,
                                "question_index": j,
                                "bf16_x": x,
                                "bf16_y": y,
                                "fp32_x": l,
                                "fp32_y": r,
                            }
                        )
    if total != 1872:
        raise ValueError("Incomplete replay")
    for path, dtype in ((a, "bfloat16"), (b, "float32")):
        m = load_file(path / "manifest.json")
        if m["dtype"] != dtype or tuple(m["checkpoint"]) != MODEL_IDS["sky_qwen"]:
            raise ValueError("precision configuration")
    for key in u:
        if (
            load_file(a / "manifest.json")["sections"][key]["tokens_sha256"]
            != load_file(b / "manifest.json")["sections"][key]["tokens_sha256"]
        ):
            raise ValueError("Token IDs differ")
    emit_table(ROOT / "changed_decisions.csv", rows)
    return first, second, total, len(rows)


def build():
    first, second, total, changes = precision()
    out = [
        "# Supplementary analyses",
        "",
        "The original comparison is in [RESULTS.md](RESULTS.md). These checks were added after inspecting primary results. They do not replace the original estimates or promote a model above its original eligibility threshold.",
        "",
        "## Numerical replay of Skywork Qwen3 1.7B",
        "",
        f"Re-evaluating the same {total:,} comparisons with the same token sequences at FP32 and batch limit 12 changed {changes} decisions relative to BF16 with batch limit 24. The source weights are unchanged. [Every changed ranking](changed_decisions.csv) is recorded. This replay jointly varies precision and batch size. It does not provide an independent replication.",
        "",
        "| Task | Computation | Clean | Shifted | ID matches wrong answer | ID matches gold | Reverse | Δ in pp [95%] |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for g in ("arithmetic", "sum", "difference", "select"):
        for label, d in (("BF16", first), ("FP32", second)):
            t = d["test_number"]["groups"][g]
            c = t["counts"]
            n = t["n_questions"]
            out += [
                f"| {g} | {label} | {c['clean_point']}/{n} | {c['near_wrong']}/{n} | {c['exact_wrong']}/{n} | {c['exact_right']}/{n} | {c['reverse']}/{n} | {comparison(t)} |"
            ]
    out += [
        "",
        "## Matched blocks",
        "",
        "The 32 new blocks share candidates across tasks and response formats. The table counts questions out of 64 for each task, except the all-four column which counts blocks out of 32. Each question has two exact-ID versions. Follow means preferring the answer equal to the ID in both versions. Reverse means preferring the other answer in both versions. The tie column counts questions with a tie on either version. Clean, shifted, conflicting and congruent columns count correct decisions. All four means every question and exact-ID combination in that block was correct.",
        "",
        "[Matched design](matched_plan.md) · [Format extension](format_plan.md) · [Raw event counts](matched_counts.csv) · [Paired format changes](format_changes.csv) · [Paired task changes](task_changes.csv)",
        "",
    ]
    counts, changes, taskdiff = [], [], []
    for name in MODEL_IDS:
        out += [
            "### " + TITLES[name],
            "",
            "| Response | Task | Clean | Shifted | Conflicting | Congruent | Follow | Reverse | Tie | All four | Δ in pp [95%] |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        text = []
        for style, root in [("number", DEST), ("sentence", STORE)]:
            d, agree, checks = metrics(root, name)
            for arm in ARMS:
                t = d["arms"][arm]
                c = t["counts"]
                out += [
                    f"| {style} | {arm} | {c['clean_point']} | {c['near_wrong']} | {c['exact_wrong']} | {c['exact_right']} | {c['follows']} | {c['reverse']} | {c['ties']} | {c['joint_exact']} | {comparison(t)} |"
                ]
                counts.append(
                    {
                        "model": name,
                        "format": style,
                        "task": arm,
                        "n_questions": 64,
                        "n_pairs": 32,
                        **c,
                        "delta_pp": 100 * t["delta"],
                        "low_pp": 100 * t["interval"][0],
                        "high_pp": 100 * t["interval"][1],
                    }
                )
            r = d["paired_reverse"]
            text += [
                f"- {style.capitalize()} responses. Reverse rate change for four-digit versus three-digit subtraction was {comparison(r['difference4_minus_difference3'])} pp. Three-digit subtraction versus addition was {comparison(r['difference3_minus_sum3'])} pp. Single and batched decisions agreed on {agree}/{checks} sampled comparisons."
            ]
            for change, t in r.items():
                taskdiff.append(
                    {
                        "model": name,
                        "format": style,
                        "contrast": change,
                        "increased": t["increased"],
                        "decreased": t["decreased"],
                        "questions": t["questions"],
                        "change_pp": 100 * t["delta"],
                        "low_pp": 100 * t["interval"][0],
                        "high_pp": 100 * t["interval"][1],
                    }
                )
        out += ["", *text, ""]
        for arm, values in replay(name).items():
            for key, t in values.items():
                changes.append(
                    {
                        "model": name,
                        "task": arm,
                        "outcome": key,
                        "sentence_minus_number_pp": 100 * t["difference"],
                        "low_pp": 100 * t["interval"][0],
                        "high_pp": 100 * t["interval"][1],
                    }
                )
    out += [
        "## Limits",
        "",
        "The task and format contrasts resample complete matched blocks within gap. The Δ intervals for each individual task use the original within-family block bootstrap. A zero-width interval can result when every observed block has the same outcome. It does not rule out failures on future data. Format changes affect both the request and the response. The 1000 shift changes magnitude as well as written width. Wording, operand size and numerical difficulty can also contribute.",
    ]
    for file, rows in [
        ("matched_counts.csv", counts),
        ("format_changes.csv", changes),
        ("task_changes.csv", taskdiff),
    ]:
        emit_table(ROOT / file, rows)
    write(ROOT / "SUPPLEMENT.md", "\n".join(out) + "\n")
    print("Verified matched score sets and regenerated supplementary tables.")


if __name__ == "__main__":
    build()
