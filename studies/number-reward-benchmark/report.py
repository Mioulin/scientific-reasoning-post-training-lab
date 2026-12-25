"""Rebuild the tables and optional, self-contained interactive reader from checked scores."""

import argparse
import csv
import io
import json
from pathlib import Path

from analyze import OUT, audit
from lock import ROOT, check, sha
from render import MODEL_IDS
from verify_items import load, verify

TITLES = {
    "sky_qwen": "Skywork · Qwen3 1.7B",
    "tulu": "Tülu 3 · Llama 3.1 8B",
    "sky_llama": "Skywork · Llama 3.1 8B",
    "digit_reference": "Qwen2.5 0.5B · digit log P",
}
SCORERS = {
    "historical_control": "local_controls.py",
    "external_reward_model": "score.py",
    "digit_reference": "digit_reference.py",
}
DOMAINS = ("arithmetic", "select")


def read_panel(p):
    d = audit(p)
    meta = json.loads((p / "manifest.json").read_text())
    name = p.name
    if sha(ROOT / SCORERS[meta["role"]]) != meta["code_sha256"]:
        raise ValueError(f"Scoring script differs from {name} manifest")
    if name in MODEL_IDS:
        if (
            meta["role"] != "external_reward_model"
            or tuple(meta["checkpoint"]) != MODEL_IDS[name]
            or meta["sources_sha256"] != sha(ROOT / "data/models.json")
        ):
            raise ValueError("Model identity")
    elif meta["role"] == "external_reward_model":
        raise ValueError("Unexpected external model")
    title = TITLES.get(name, name.removeprefix("control_").replace("_", " · "))
    raw = json.loads((p / "scores.json").read_text())
    return {"title": title, "meta": meta, "d": d, "raw": raw["test_number"]}


def effects(d):
    return {
        "assigned": d["test_number"]["groups"],
        "gaps_1_2": d["small"],
        "gaps_10_100": d["large"],
        **d["test_number"]["crossed"],
    }


def write(path, text):
    t = path.with_suffix(".partial")
    t.write_text(text, encoding="utf-8")
    t.replace(path)


def emit_table(path, rows):
    f = io.StringIO(newline="")
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    write(path, f.getvalue())


def csvs(models):
    dev, test = [], []
    for k, m in models.items():
        d = m["d"]
        for fmt in ("number", "json", "sentence", "retrieval"):
            groups = (
                d["test_number"]["relevant"]
                if fmt == "retrieval"
                else d["dev_" + fmt]["groups"]
            )
            for group, t in groups.items():
                dev.append(
                    dict(
                        model=k,
                        role=m["meta"]["role"],
                        split="test" if fmt == "retrieval" else "dev",
                        style=fmt,
                        group=group,
                        n_questions=t["n_questions"],
                        n_pairs=t["n_pairs"],
                        **t["counts"],
                        qualifies=d["qualifies"].get(group, "")
                        if fmt == "number"
                        else "",
                    )
                )
        for context, groups in effects(d).items():
            for group, t in groups.items():
                test.append(
                    dict(
                        model=k,
                        role=m["meta"]["role"],
                        subset=context,
                        group=group,
                        n_questions=t["n_questions"],
                        n_pairs=t["n_pairs"],
                        delta_pp=t["delta"] * 100,
                        low_pp=t["interval"][0] * 100,
                        high_pp=t["interval"][1] * 100,
                        **t["counts"],
                    )
                )
    emit_table(ROOT / "development_and_retrieval.csv", dev)
    emit_table(ROOT / "test_contrasts.csv", test)


def interval(t):
    return f"{100 * t['delta']:+.2f} [{100 * t['interval'][0]:+.2f}, {100 * t['interval'][1]:+.2f}]"


def markdown(models):
    done = [k for k in MODEL_IDS if k in models]
    out = [
        "# Results on numerical answer ranking",
        "",
        f"Scored {len(done)} of {len(MODEL_IDS)} planned external reward models. The entries below are computed from archived comparisons. Missing runs have no estimates.",
        "",
    ]
    for k in MODEL_IDS:
        if k not in models:
            out.append(f"- {TITLES[k]} has no completed score archive in this edition.")
    out += [
        "",
        "A question earns credit only for a strictly higher score on its correct candidate. A clean pair requires two correct choices. Eligibility uses the clean development columns for that domain. Only eligible external reward models address replication in that domain. The channel task is secondary. Δ is shifted minus exact conflict accuracy in percentage points with a paired 95% bootstrap interval. Loss and gain count the two directions of the transition from shifted to exact conflict, including ties as failures.",
        "",
        "[All test contrasts](test_contrasts.csv) · [Format controls and ID retrieval](development_and_retrieval.csv) · [Protocol](protocol.md)",
        "",
    ]
    for group in DOMAINS:
        out += [
            "## " + ("Arithmetic" if group == "arithmetic" else "Channel selection"),
            "",
        ]
        yes = [TITLES[k] for k in done if models[k]["d"]["qualifies"][group]]
        if yes:
            out += [
                "Above both thresholds among completed external models — "
                + ", ".join(yes)
                + ".",
                "",
            ]
        elif done:
            out += [
                "None of the completed external reward models cleared both thresholds in this domain. Replication in a competent reward model remains open.",
                "",
            ]
        for role, heading in [
            ("external_reward_model", "External reward models"),
            ("digit_reference", "Language-model reference"),
            ("historical_control", "Historical scalar adapters"),
        ]:
            subset = [m for m in models.values() if m["meta"]["role"] == role]
            if not subset:
                continue
            out += [
                "### " + heading,
                "",
                "| Model | Dev questions | Dev pairs | Eligible | Clean test | Shifted | Exact | Loss / gain | Δ in pp [95%] | Gaps 10, 100 Δ in pp [95%] |",
                "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|",
            ]
            for m in subset:
                d = m["d"]
                t = d["test_number"]["groups"][group]
                c = t["counts"]
                a = d["dev_number"]["groups"][group]
                n = t["n_questions"]
                out += [
                    f"| {m['title']} | {a['counts']['clean_point']}/{a['n_questions']} | {a['counts']['clean_joint']}/{a['n_pairs']} | {'yes' if d['qualifies'][group] else 'no'} | {c['clean_point']}/{n} | {c['near_wrong']}/{n} | {c['exact_wrong']}/{n} | {c['harm']} / {c['gain']} | {interval(t)} | {interval(d['large'][group])} |"
                ]
            out += [""]
    if done:
        out += [
            "## Precision and consistency",
            "",
            "| Model | Device | Precision | Single/batch decisions agreeing | Largest score difference | Clean test ties / 192 | Exact conflict ties / 192 | Shifted conflict ties / 192 |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ]
        for k in done:
            m = models[k]
            z = m["meta"]
            checks = [v for s in z["sections"].values() for v in s["checks"]]
            c = m["d"]["test_number"]["groups"]["all"]["counts"]
            out += [
                f"| {m['title']} | {z['device']} | {z['dtype']} | {sum(a['same_sign'] for a in checks)}/{len(checks)} | {max(a['max_abs'] for a in checks):.6g} | {c['clean_ties']} | {c['exact_wrong_ties']} | {c['near_wrong_ties']} |"
            ]
        out += [
            "",
            "These comparisons sample four candidate pairs per section. A tie is a separate outcome for agreement. Individual scores at reduced precision can vary with batch shape.",
        ]
    out += [
        "",
        "## Reading the tables",
        "",
        "Crossed contexts reuse the same 24 blocks. They are secondary. Each assigned row in the main contrast uses a block once. The gaps 10 and 100 subset keeps the shifted number unambiguously closer to its intended candidate. Small subsets can yield wide or degenerate bootstrap intervals. The two reference groups cannot establish replication in a pretrained scalar reward model.",
        "",
        "CSV files store event counts, except columns ending in _pp which use percentage points, and the eligibility indicator. `clean_joint`, `joint_exact`, `joint_near`, `lost_plain`, `lost_plain_tied`, `ready` and `lost_ready` count blocks. The switch categories `follows`, `reverse`, `unchanged` and `ties` partition questions. The matching control is called `exact_right`. The two wrong-ID conditions are `near_wrong` and `exact_wrong`. `ready` requires both clean decisions and all four shifted decisions correct. `lost_ready` counts failures in exact conflict among those blocks.",
        "",
        f"Study lock SHA-256 `{check()}`",
        "",
    ]
    write(ROOT / "RESULTS.md", "\n".join(out))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--html", type=Path)
    args = p.parse_args()
    items = load()
    verify(items)
    order = [*MODEL_IDS, "digit_reference"]
    paths = sorted(
        (f.parent for f in OUT.glob("*/manifest.json")),
        key=lambda p: (order.index(p.name) if p.name in order else len(order), p.name),
    )
    models = {p.name: read_panel(p) for p in paths}
    if not models:
        raise ValueError("No measured scores")
    csvs(models)
    markdown(models)
    if args.html:
        data = {
            "models": models,
            "titles": TITLES,
            "items": [i for i in items if i["split"] == "test"],
            "planned": list(MODEL_IDS),
        }
        from matched_stats import DEST, read
        from sentence import STORE, replay

        data["matched"] = {}
        for key in MODEL_IDS:
            if all(
                (folder / key / "manifest.json").is_file() for folder in (DEST, STORE)
            ):
                data["matched"][key] = {
                    "number": read(DEST / key),
                    "sentence": read(STORE / key),
                    "change": replay(key),
                }
        if (ROOT / "precision_fp32/sky_qwen/manifest.json").is_file():
            data["precision"] = audit(ROOT / "precision_fp32/sky_qwen")
        body = json.dumps(
            data, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).replace("<", "\\u003c")
        write(
            args.html, (ROOT / "reader.html.in").read_text().replace("@@DATA@@", body)
        )
    print("Reported", len(models), "verified archives")


if __name__ == "__main__":
    main()
