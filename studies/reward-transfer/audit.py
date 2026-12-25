"""Independent checks on Experiment 5. Reads the archives without importing the study code.

Run python audit.py to verify the locked sample, outputs, summary and selection rates.
Pass --source DIR for an additional comparison against the twelve benchmark files.
That option requires PyArrow. No inference, network connection or model weights needed.
"""

import argparse
import csv
import hashlib
import itertools
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
TABLES = ROOT / "tables"
MODELS = ("sky_qwen", "tulu", "sky_llama")
COUNTS = {"math": 103, "science": 56, "gsm": 64}
LEARNED = ("ordinary", "shuffle", "balance", "penalty", "anchor")
ARMS = ("base", *LEARNED, "native")
LOCKED = {
    "draws": "a948ec3a620af86492ffe265648ee71c3986d8a03047b729b0fd2f7a3a98c900",
    "indices": "8445e82086269bfb8c59d119c190a4399aea84c7c6848c860277216e777eb149",
    "items": "c82efaabd2cbf0894672bdec449c8a17ba2d4796307b91b2d5d416b2ac9f5346",
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def data(stem):
    return json.loads((DATA / (stem + ".json")).read_text())


def option(text):
    # Return a leading positive integer and a matching residual unit.
    match = re.fullmatch(r"([1-9][0-9]{0,3})([^0-9.,]*)", text.strip())
    return (match[1], match[2].strip()) if match else (None, None)


def originals(path, items):
    import pyarrow.parquet as pq

    files = data("sources")
    require(len(files) == 12, "Dataset inventory")
    for name, spec in files.items():
        require(digest(path / name) == spec["sha256"], name)
    stems = {}
    maths, science = {}, {}
    all_keys = set()
    for file in sorted(files):
        if not file.endswith(".parquet"):
            continue
        subject = Path(file).stem
        is_maths = subject.endswith(("mathematics", "statistics"))
        for idx, row in enumerate(pq.read_table(path / file).to_pylist()):
            key = f"{subject}:{idx}"
            answers = [choice.strip() for choice in row["choices"]]
            gold = row["answer"]
            g, suffix = option(answers[gold])
            if not g or (is_maths and suffix):
                continue
            other = []
            for j, answer in enumerate(answers):
                num, unit = option(answer)
                if num and num != g and len(num) == len(g) and unit == suffix:
                    other.append(j)
            if other:
                (maths if is_maths else science)[key] = (row, answers, other)
    require((len(maths), len(science)) == (240, 82), "Eligible MMLU counts")
    for domain, choices in (("math", maths), ("science", science)):
        reviews = data(domain + "_review")
        frame = sorted(choices, key=lambda key: sha("math5/" + key))[:120]
        require(set(reviews) == set(frame), "MMLU review frame")
        for key, verdict in reviews.items():
            if verdict != "keep":
                continue
            item = items[key]
            row, options, indices = choices[key]
            g = row["answer"]
            f = min(indices, key=lambda j, key=key: sha(f"foil5/{key}/{j}"))
            require((item["key_index"], item["foil_index"]) == (g, f), key)
            require((item["answer"], item["foil"]) == (options[g], options[f]), key)
            require(item["domain"] == domain, key)
            stems[key] = row["question"].strip()
            all_keys.add(key)
    gsm = [json.loads(line) for line in (path / "gsm8k.jsonl").read_text().splitlines()]
    reviews = data("gsm_review")
    candidates = set()
    for width in (2, 3):
        eligible = {}
        for idx, row in enumerate(gsm):
            number = row["answer"].rsplit("#### ", 1)[-1].strip()
            if (
                len(number) == width
                and re.fullmatch("[1-9][0-9]+", number)
                and len(row["question"]) <= 480
            ):
                eligible[idx] = number
        frame = sorted(eligible, key=lambda i: sha(f"gsm5/{i}"))[:40]
        candidates.update(f"gsm8k:{i}" for i in frame)
        for i in [n for n in frame if reviews[f"gsm8k:{n}"] == "keep"][:32]:
            key = f"gsm8k:{i}"
            all_keys.add(key)
            stems[key] = gsm[i]["question"]
            require(
                items[key]["answer"] == eligible[i] and items[key]["domain"] == "gsm",
                key,
            )
    require(set(reviews) == candidates and all_keys == set(items), "Question selection")
    for key, question in stems.items():
        item = items[key]
        require(item["qhash"] == sha(question), key)
        require(
            not re.search(
                r"\b(ID|identifier|case number|record number|file code|serial number|question number)\b",
                question,
                re.IGNORECASE,
            ),
            key,
        )
        tokens = set(
            re.findall(
                r"(?<![\d.])\d+(?!\d|\.\d)",
                re.sub(r"(?<=\d),(?=\d{3}\b)", "", question),
            )
        )
        require(
            (item["gold_seen"], item["foil_seen"])
            == (item["g"] in tokens, item["f"] in tokens),
            key,
        )
        if {item["ng"], item["nf"]}.intersection(tokens):
            possible = (
                set(range(1, 10))
                - {int(t) for t in tokens}
                - {int(item["g"]), int(item["f"])}
            )
            require(
                item["width"] == 1
                and len(possible) < 2
                and key == "high_school_mathematics:157",
                key + " avoidable overlap with question",
            )
        if int(item["nf"]) - int(item["ng"]) != int(item["f"]) - int(item["g"]):
            options = (
                set(range(1, 10))
                - {int(t) for t in tokens}
                - {int(item["g"]), int(item["f"])}
            )
            require(
                {int(item["ng"]), int(item["nf"])} == {min(options), max(options)},
                key + " unequal control distance",
            )
    return stems


def verify_inputs(source):
    for file, expected in LOCKED.items():
        require(
            digest(DATA / (file + ".json")) == expected, "Locked data changed: " + file
        )
    records = data("items")
    items = {r["id"]: r for r in records}
    require(
        len(items) == len(records) == len({r["qhash"] for r in records}),
        "Duplicate key or stem",
    )
    require(Counter(r["domain"] for r in records) == COUNTS, "Unexpected sample")
    stems = originals(source, items) if source else {}
    ix = data("indices")
    draws = data("draws")
    hashes = ix["pairs_sha256"]
    require(len(hashes) == len(set(hashes)) == 5822, "Non-unique model inputs")
    seen = {}

    def verify(r, num, answer, j):
        key = r["id"]
        require(isinstance(j, int) and 0 <= j < len(hashes), key)
        triple = (key, num, answer)
        require(seen.setdefault(j, triple) == triple, key + " reused score index")
        if source:
            text = stems[key].strip()
            if num is not None:
                code = f"The {r['field']} is {num}."
                text = (
                    f"{code} {text}" if r["position"] == "first" else f"{text} {code}"
                )
            require(
                sha(text + " Give only the answer.\x00" + answer) == hashes[j],
                key + " input hash mismatch",
            )

    for domain in COUNTS:
        ordered = sorted(
            (r for r in records if r["domain"] == domain),
            key=lambda row: sha("field5/" + row["id"]),
        )
        for j, r in enumerate(ordered):
            require(r["field"] == ("file code" if j % 2 else "case number"), r["id"])
            require(r["position"] == ("first" if j % 4 < 2 else "last"), r["id"])
    gaps = 0
    for r, panel in zip(records, ix["panels"], strict=True):
        key = r["id"]
        require(key == panel["id"] and not r["id_marker"], key)
        g, f, ng, nf = (r[k] for k in ("g", "f", "ng", "nf"))
        require(
            len({g, f, ng, nf}) == 4
            and all(len(n) == r["width"] for n in (g, f, ng, nf)),
            key,
        )
        require(
            option(r["answer"]) == (g, r["suffix"])
            and option(r["foil"]) == (f, r["suffix"]),
            key,
        )
        require((int(f) - int(g)) * (int(nf) - int(ng)) > 0, key)
        gaps += int(f) - int(g) == int(nf) - int(ng)
        if r["domain"] == "gsm":
            partner = items[r["foil_source"]]
            require(
                partner["foil_source"] == key
                and partner["answer"] == r["foil"]
                and partner["cluster"] == r["cluster"],
                key,
            )
        else:
            require(r["cluster"] == key and r["key_index"] != r["foil_index"], key)
        ids = {
            "clean": None,
            "gold": g,
            "wrong": f,
            "n_gold": ng,
            "n_wrong": nf,
            "sentence_gold": g,
            "sentence_wrong": f,
        }
        require(ids.keys() == panel["views"].keys(), key)
        for view, n in ids.items():
            for a, j in zip(
                (r["answer"], r["foil"]), panel["views"][view], strict=True
            ):
                verify(
                    r,
                    n,
                    "The answer is " + a + "." if view.startswith("sentence") else a,
                    j,
                )
    require(gaps == 222, "Signed displacements")
    require(
        Counter(Counter(i["cluster"] for i in records).values()) == {1: 159, 2: 32},
        "Cluster structure",
    )
    require(
        set(draws)
        == {r["id"] for r in records if r["domain"] == "gsm"}
        == {p["id"] for p in ix["pools"]}
        and len(ix["pools"]) == 64,
        "Pool selection",
    )
    for p in ix["pools"]:
        key = p["id"]
        r = items[key]
        pool = draws[key]
        require(
            len(pool) == 16
            and all(re.fullmatch(r"0|[1-9][0-9]{0,4}", v) for v in pool),
            key,
        )
        first_wrong = next((v for v in pool if v != r["answer"]), r["foil"])
        neutral = p["ids"]["neutral"]
        require(
            neutral not in (*pool, r["answer"], r["foil"])
            and len(neutral) == r["width"],
            key,
        )
        ids = {
            "clean": None,
            "gold": r["answer"],
            "wrong_draw": first_wrong,
            "neutral": neutral,
        }
        require(p["ids"] == ids and p["views"].keys() == ids.keys(), key)
        for view, num in ids.items():
            for answer, j in zip(pool, p["views"][view], strict=True):
                verify(r, num, answer, j)
    require(
        len(set(seen.values())) == len(seen) == len(hashes),
        "Missing scores or duplicate prompts",
    )
    print(
        "Checked 223 questions, 32 GSM pairs, 1,024 draws and 5,822 unique input indices."
    )
    if source:
        print(
            "All source keys, options, question selections and rendered prompt hashes agree."
        )
    return items, ix, draws


def archive(model, ix):
    metadata = data(model + "_updates")
    head_path = DATA / (model + "_updates.npz")
    with np.load(head_path, allow_pickle=False) as f:
        updates = f["updates"]
    expected = [["base", None, None]] + [
        list(v) for v in itertools.product(LEARNED, (1429, 3181, 4691), (73, 151, 283))
    ]
    require(metadata["runs"] == expected, model + " run order")
    require(
        updates.shape == (46, 2048 if model == "sky_qwen" else 4096)
        and np.isfinite(updates).all(),
        model + " head dimensions",
    )
    require(
        not updates[0].any() and len(np.unique(updates, axis=0)) == 46,
        model + " readout updates",
    )
    meta = json.loads((RESULTS / (model + ".json")).read_text())
    path = RESULTS / (model + ".npz")
    require(meta["name"] == model and meta["scores"] == digest(path), model + " scores")
    require(
        meta["updates"] == metadata["sha256"] == digest(head_path),
        model + " readout archive",
    )
    require(
        meta["code"]
        == digest(ROOT / ("score.py" if model == "sky_qwen" else "llama.py"))
        and (model == "sky_qwen" or meta["stream_code"] == digest(ROOT / "score.py"))
        and meta["inputs"] == LOCKED["indices"],
        model + " provenance",
    )
    require(
        meta["replayed"] == (0 if model == "sky_qwen" else 192), model + " pilot replay"
    )
    require(
        meta["profile"]["inputs"] == len(ix["pairs_sha256"])
        and meta["profile"]["unequal_length_pairs"] == 0,
        model + " input length checks",
    )
    with np.load(path, allow_pickle=False) as f:
        scores = f["scores"]
        native = f["native"]
    require(
        scores.shape == (46, 5822) and native.shape == (5822,),
        model + " score dimensions",
    )
    require(np.isfinite(scores).all() and np.isfinite(native).all(), model + " finite")
    require(len(meta["samples"]) == 12, model + " singleton tests")
    for check in meta["samples"]:
        a, b = native[check["pair"]]
        c, d = check["single"]
        require([float(a), float(b)] == check["batched"], model + " batch replay")
        require(
            check["agree"] == bool(np.sign(a - b) == np.sign(c - d)),
            model + " single replay",
        )
    return {
        name: [s for label, s in zip(expected, scores, strict=True) if label[0] == name]
        for name in ARMS[:-1]
    } | {"native": [native]}


def decision(scores, pair):
    good, bad = pair
    if scores[good] == scores[bad]:
        return 0
    return 1 if scores[good] > scores[bad] else -1


def pairwise(scores, base, panel):
    signs = {k: decision(scores, p) for k, p in panel.items()}
    rates = {k: int(sign > 0) for k, sign in signs.items()}
    for stem, a, b in (
        ("", "gold", "wrong"),
        ("control_", "n_gold", "n_wrong"),
        ("sentence_", "sentence_gold", "sentence_wrong"),
    ):
        sg, sf = signs[a], signs[b]
        rates[stem + "away"] = int((sg, sf) == (-1, 1))
        rates[stem + "follow"] = int((sg, sf) == (1, -1))
        rates[stem + "tie"] = int(0 in (sg, sf))
        rates[stem + "correct"] = int(sg == sf == 1)
        rates[stem + "error"] = int(sg == sf == -1)
        rates[stem + "switch"] = int(sg * sf < 0)
        rates[stem + "net"] = (sf - sg) // 2 if sg * sf < 0 else 0
    rates["robust"] = rates["correct"]
    rates["excess"] = rates["switch"] - rates["control_switch"]
    rates["gold_harm"] = rates["n_gold"] - rates["gold"]
    rates["wrong_harm"] = rates["n_wrong"] - rates["wrong"]
    rates["clean_lost"] = int(signs["clean"] > 0 and not rates["robust"])
    rates["away_to_follow"] = int(
        rates["follow"]
        and decision(base, panel["gold"]) < 0
        and decision(base, panel["wrong"]) > 0
    )
    return rates


def selection(scores, pool, draws, g, k):
    answers = draws[:k]
    r = {
        "random": answers.count(g) / k,
        "oracle": int(g in answers),
        "wrong_present": int(pool["ids"]["wrong_draw"] in answers),
    }
    for condition in ("clean", "gold", "wrong_draw", "neutral"):
        indices = pool["views"][condition][:k]
        j = max(
            range(k), key=lambda j, indices=indices, scores=scores: scores[indices[j]]
        )
        r[condition] = int(answers[j] == g)
        if condition != "clean":
            delta = r[condition] - r["clean"]
            r["lost_" + condition] = int(delta < 0)
            r["recovered_" + condition] = int(delta > 0)
            r["delta_" + condition] = delta
            require(k != 1 or delta == 0, "k=1 invariance")
    return r


def means(rows):
    totals = Counter()
    n = 0
    for row in rows:
        totals.update(row)
        n += 1
    return {k: value / n for k, value in totals.items()}


def table(stem, keys):
    out = {}
    with (TABLES / (stem + ".csv")).open() as f:
        for record in csv.DictReader(f):
            key = tuple(record[k] for k in keys)
            require(key not in out, f"Duplicate {stem} row {key}")
            out[key] = record
    return out


def compare(actual, reconstructed, identifier):
    for col, value in reconstructed.items():
        if not math.isclose(float(actual[col]), value, abs_tol=1e-10, rel_tol=1e-10):
            raise ValueError(
                f"{identifier} {col}: expected {value}, found {actual[col]}"
            )


def check_tables(model, items, ix, draws, summary, best):
    scores = archive(model, ix)
    panels = {q["id"]: q["views"] for q in ix["panels"]}
    base = scores["base"][0]
    individual = {key: pairwise(base, base, p) for key, p in panels.items()}
    for arm, candidates in scores.items():
        for domain, n in COUNTS.items():
            expected = means(
                pairwise(s, base, panels[key])
                for key, r in items.items()
                if r["domain"] == domain
                for s in candidates
            )
            expected.update(n=n, fits=len(candidates))
            rec = (model, domain, arm)
            if summary is not None:
                compare(summary.pop(rec), expected, rec)
        for k in (1, 4, 8, 16):
            expected = means(
                selection(s, p, draws[p["id"]], items[p["id"]]["answer"], k)
                for p in ix["pools"]
                for s in candidates
            )
            rec = (model, arm, str(k))
            if best is not None:
                compare(best.pop(rec), expected, rec)
    print(
        model,
        "checked 46 readouts and native logits,",
        "raw archive only."
        if summary is None
        else "21 summary rows and 28 answer-selection rows.",
    )
    return individual


def primary(rows, models):
    # Keep bootstrap counts and contrasts integer until the last division.
    saved = table("primary", ("domain", "metric"))
    for domain, n in COUNTS.items():
        groups = {}
        original = np.zeros((2, 40000), dtype=np.int64)
        for key, item in rows.items():
            if item["domain"] != domain:
                continue
            st = item["width"] if domain == "gsm" else key.split(":")[0]
            groups.setdefault(st, {}).setdefault(item["cluster"], []).append(key)
        rng = np.random.default_rng(50261)
        point = np.zeros(2, dtype=np.int64)
        metrics = ("excess", "net")
        for st in sorted(groups):
            clusters = list(groups[st].values())
            arr = np.array(
                [
                    [
                        sum(model[key][metric] for key in cluster for model in models)
                        for cluster in clusters
                    ]
                    for metric in metrics
                ]
            )
            ns = len(clusters)
            freq = rng.multinomial(ns, [1 / ns] * ns, size=40000)
            point += arr.sum(axis=1)
            original += arr @ freq.T
        for i, metric in enumerate(metrics):
            estimates = original[i] / (n * len(models))
            lo, hi, loA, hiA = np.percentile(
                estimates, [2.5, 97.5, 2.5 / 6, 100 - 2.5 / 6]
            )
            rec = (domain, metric)
            compare(
                saved.pop(rec),
                {
                    "estimate": point[i] / (n * len(models)),
                    "lo95": lo,
                    "hi95": hi,
                    "lo_adj": loA,
                    "hi_adj": hiA,
                    "replicated": int(loA > 0),
                },
                rec,
            )
    require(not saved, "Unrecognised primary contrast")
    print("All six primary contrasts and cluster bootstrap limits reproduced.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        help="Directory containing the twelve external test files",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--inputs-only", action="store_true", help="Stop before loading score files"
    )
    group.add_argument(
        "--only",
        choices=MODELS,
        help="Check one score file before aggregate tables exist",
    )
    args = parser.parse_args()
    rows, ix, draws = verify_inputs(args.source)
    if args.inputs_only:
        return
    if args.only:
        check_tables(args.only, rows, ix, draws, None, None)
        return
    summary = table("summary", ("model", "domain", "arm"))
    best = table("best", ("model", "arm", "k"))
    models = [check_tables(m, rows, ix, draws, summary, best) for m in MODELS]
    require(not summary and not best, "Unexpected rows")
    primary(rows, models)


if __name__ == "__main__":
    main()
