"""Frozen RoBERTa and two ridge heads. Verification uses only the Python standard library."""

import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
from collections import Counter, defaultdict
from pathlib import Path

from .data import response

OUT = Path("reports/roberta_probe")
DATA = Path("experiments/pairs/items.jsonl")
HEADS = ("one_sided", "mirrored")
VIEWS = ("standard", "paraphrase", "one_sided_control")
COUNTS = (
    "pairs",
    "correct",
    "both_correct",
    "both_wrong",
    "mixed",
    "unchanged",
    "same_rank",
    "ties",
    "point_ties",
)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def inputs():
    files = (
        OUT / "PLAN.md",
        OUT / "config.json",
        DATA,
        Path("src/scireason/roberta_probe.py"),
        Path("src/scireason/data.py"),
    )
    hashes = {p.as_posix(): digest(p) for p in files}
    check(hashes == json.loads((OUT / "lock.json").read_text()), "Protocol or data changed")
    rows = [json.loads(line) for line in DATA.read_bytes().splitlines()]
    train, test = ([r for r in rows if r["split"] == s] for s in ("train", "test"))
    check(len(train) == 192 and len(test) == 384, "Unexpected sample size")
    return json.loads((OUT / "config.json").read_text()), train, test


def alternatives(row, condition):
    x, y = row["values"]
    if condition == "mirrored":
        return ((x, y), (x, y))
    if condition == "one_sided":
        return ((x, y), (y, row["foil"]))
    raise ValueError("Unknown condition")


def design(train, features, condition):
    import torch

    differences = []
    for row in train:
        check(row["split"] == "train", "Only train rows may enter the fit")
        choices = alternatives(row, condition)
        for q, target, (a, b) in zip(row["questions"], row["values"], choices, strict=True):
            check(target in (a, b) and a < b, "Invalid preference")
            wrong = b if target == a else a
            differences.append(features[q, target] - features[q, wrong])
    return torch.stack(differences)


def fit(d, penalty):
    """Mean squared margin error plus penalty * ||w||². Return the slope in original units."""
    import torch

    scale = d.square().sum(dim=1).mean().sqrt()
    check(torch.isfinite(scale) and scale > 0, "Invalid train scale")
    x = d / scale
    gram = x.T @ x / len(x)
    gram.diagonal().add_(penalty)
    w = torch.linalg.solve(gram, x.mean(dim=0))
    diagnostics = {
        "n": len(d),
        "scale": scale.item(),
        "objective": ((x @ w - 1).square().mean() + penalty * w.square().sum()).item(),
        "residual_l2": (gram @ w - x.mean(dim=0)).norm().item(),
    }
    return w / scale, diagnostics


def load_encoder(snapshot, cfg):
    for name, sha in cfg["sha256"].items():
        path = snapshot / name
        check(digest(path) == sha, f"Snapshot hash mismatch for {name}")
        if name == "model.safetensors" and path.is_symlink():
            check(path.resolve().name == sha, "Unexpected model blob name")
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = str(cfg["threads"])
    import torch
    import transformers

    torch.set_num_threads(cfg["threads"])
    torch.set_num_interop_threads(cfg["interop_threads"])
    tokenizer = transformers.AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    encoder, info = transformers.RobertaModel.from_pretrained(
        snapshot,
        local_files_only=True,
        use_safetensors=True,
        add_pooling_layer=False,
        dtype=torch.float32,
        attn_implementation=cfg["attention"],
        device_map="cpu",
        output_loading_info=True,
    )
    check(not any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")), "Bad encoder")
    check(all(k.startswith("lm_head.") for k in info["unexpected_keys"]), "Unexpected checkpoint keys")
    encoder.requires_grad_(False).eval()
    check(encoder.device.type == "cpu" and encoder.dtype == torch.float32, "Wrong runtime")
    runtime = {
        "python": platform.python_version(),
        "cpu_architecture": platform.machine(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "intraop": torch.get_num_threads(),
        "interop": torch.get_num_interop_threads(),
        "tokenizer": type(tokenizer).__name__,
        "unused_keys": sorted(info["unexpected_keys"]),
    }

    @torch.no_grad()
    def encode(keys):
        result = {}
        keys = list(dict.fromkeys(keys))
        size = cfg["batch_size"]
        for start in range(0, len(keys), size):
            batch = keys[start : start + size]
            tokens = tokenizer(
                [q for q, _ in batch],
                [response(v) for _, v in batch],
                padding=True,
                truncation=False,
                return_tensors="pt",
            )
            x = encoder(**tokens).last_hidden_state[:, 0, :].contiguous()
            check(x.shape == (len(batch), 768) and torch.isfinite(x).all(), "Bad representations")
            result.update(zip(batch, x.unbind(), strict=True))
        return result

    return encode, runtime


def keys(rows, field, control):
    for row in rows:
        x, y = row["values"]
        q0, q1 = row[field]
        yield from ((q0, x), (q0, y), (q1, x), (q1, y))
        if control:
            yield q1, row["foil"]


def layout(test):
    for row in test:
        for view in VIEWS:
            pairs = alternatives(row, "one_sided" if view == "one_sided_control" else "mirrored")
            field = "paraphrases" if view == "paraphrase" else "questions"
            yield row, view, pairs, row[field]


def evaluate(test, encode, slopes):
    features = encode([*keys(test, "questions", True), *keys(test, "paraphrases", False)])
    records = []
    for row, view, pairs, questions in layout(test):
        scores = {
            name: [
                [features[q, v].dot(w).item() for v in candidates]
                for q, candidates in zip(questions, pairs, strict=True)
            ]
            for name, w in slopes.items()
        }
        records.append({"id": row["id"], "view": view, "candidates": pairs, "scores": scores})
    return records


def outcomes(targets, pairs, scores):
    result = Counter(pairs=1)
    choices = []
    for target, pair, values in zip(targets, pairs, scores, strict=True):
        a, b = values
        check(all(type(v) in (int, float) and math.isfinite(v) for v in values), "Invalid score")
        if a == b:
            result["point_ties"] += 1
        else:
            choices.append(int(b > a))
            result["correct"] += pair[choices[-1]] == target
    if len(choices) < 2:
        result["ties"] = 1
    else:
        result[("both_wrong", "mixed", "both_correct")[result["correct"]]] = 1
        result["unchanged"] = int(pairs[0][choices[0]] == pairs[1][choices[1]])
        result["same_rank"] = int(choices[0] == choices[1])
    return result


def summarize(test, records):
    totals = defaultdict(Counter)
    seen = {}
    for (row, view, pairs, questions), record in zip(layout(test), records, strict=True):
        check((row["id"], view) == (record["id"], record["view"]), "Unexpected result order")
        check(tuple(map(tuple, record["candidates"])) == pairs, "Candidates differ from design")
        check(set(record["scores"]) == set(HEADS), "Missing or unexpected head")
        for head in HEADS:
            scores = record["scores"][head]
            result = outcomes(row["values"], pairs, scores)
            for q, pair, vals in zip(questions, pairs, scores, strict=True):
                for v, score in zip(pair, vals, strict=True):
                    check(seen.setdefault((head, q, v), score) == score, "Inconsistent repeated score")
            for family in (row["family"], "all"):
                totals[view, head, family].update(result)
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(["view", "head", "family", "point_accuracy", *COUNTS])
    for key, counts in sorted(totals.items()):
        accuracy = counts["correct"] / (2 * counts["pairs"])
        writer.writerow([*key, f"{accuracy:.6f}", *(counts[k] for k in COUNTS)])
    return text.getvalue()


def dumps(data):
    return json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"


def run(snapshot):
    cfg, train, test = inputs()
    encode, runtime = load_encoder(snapshot, cfg)
    features = encode(keys(train, "questions", True))
    slopes, fits = {}, {}
    for name in HEADS:
        d = design(train, features, name)
        check(len(d) == cfg["train_preferences"], "Wrong count")
        slopes[name], fits[name] = fit(d, cfg["regularization"])
    records = evaluate(test, encode, slopes)
    table = summarize(test, records)
    raw = "".join(json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in records)
    (OUT / "scores.jsonl").write_bytes(raw.encode())
    (OUT / "metrics.csv").write_bytes(table.encode())
    hashes = {name: digest(OUT / name) for name in ("lock.json", "scores.jsonl", "metrics.csv")}
    (OUT / "manifest.json").write_bytes(dumps({"runtime": runtime, "fits": fits, "sha256": hashes}).encode())


def verify():
    cfg, _, test = inputs()
    manifest = json.loads((OUT / "manifest.json").read_text())
    for name in ("lock.json", "scores.jsonl", "metrics.csv"):
        check(digest(OUT / name) == manifest["sha256"][name], f"Changed artifact {name}")
    for head in HEADS:
        check(manifest["fits"][head]["n"] == cfg["train_preferences"], "Bad fit count")
    scores = [json.loads(line) for line in (OUT / "scores.jsonl").read_bytes().splitlines()]
    check(summarize(test, scores).encode() == (OUT / "metrics.csv").read_bytes(), "Incorrect metrics")
    print(f"Verified {len(scores)} scored item views, paired inputs, hashes and all reported counts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, help="Run inference with a local snapshot. Omit to verify.")
    args = parser.parse_args()
    if args.snapshot is not None:
        run(args.snapshot)
    verify()
