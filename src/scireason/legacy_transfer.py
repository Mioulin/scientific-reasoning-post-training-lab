"""Offline transfer of the original v2 scalar reward adapter to compact test pairs."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

from .data import SYSTEM, messages, response
from .pairs_verify import verify

REPORT = Path("reports/legacy_transfer")
ITEMS = Path("experiments/pairs/items.jsonl")
OLD = Path("experiments/reward_test.jsonl")
SETUP = Path("experiments/reward_setup.json")
ADAPTER = {
    "adapter_model.safetensors": "a092aab906e4d5965e0c311d6fd72ccdc45bc2729a5c986de45d94a3844909cf",
    "adapter_config.json": "6589fefa1387734f9bb884e8ba743b0e5350aae996051d67295bb3ac27386ca6",
}
ARITHMETIC = ("rate", "difference", "mean")
FAMILIES = (*ARITHMETIC, "lookup", "sum", "maximum")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def inputs():
    setup = json.loads(SETUP.read_text())
    if setup["config"]["seed"] != 42 or setup["model"] != json.loads(Path("configs/model.json").read_text()):
        raise ValueError("v2 model configuration or seed mismatch")
    if sha(ITEMS) != json.loads(Path("configs/pairs.json").read_text())["items_sha256"]:
        raise ValueError("unexpected pairs file")
    rows = read_jsonl(ITEMS)
    verify(rows)
    old = read_jsonl(OLD)
    if len(old) != 120 or len({r["family"] for r in old[::12]}) != 10:
        raise ValueError("unexpected v2 test file")
    return [r for r in rows if r["split"] == "test"], old[::12]


def check_anchors(anchors, old):
    errors = []
    for replay, original in zip(anchors, old, strict=True):
        a, b = original["reward_chosen"], original["reward_rejected"]
        u, v = replay["replayed"]
        if replay["id"] != original["id"] or replay["archived"] != [a, b]:
            raise ValueError("wrong v2 reference")
        if not all(math.isfinite(x) for x in (u, v)) or (a - b) * (u - v) <= 0:
            raise ValueError("changed v2 ranking")
        errors.extend([abs(a - u), abs(b - v)])
    if max(errors) >= 0.01:
        raise ValueError("v2 score drift exceeds tolerance")
    return max(errors)


def score_all(assets, output):
    """Read local weights only. A batch contains independent, complete chats."""
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, set_seed

    rows, old = inputs()
    adapter = assets / "checkpoints/reward/final"
    if {name: sha(adapter / name) for name in ADAPTER} != ADAPTER:
        raise ValueError("expected the original v2 reward adapter and configuration")
    cfg = json.loads(Path("configs/model.json").read_text())
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    set_seed(42)
    kwargs = {"revision": cfg["revision"], "cache_dir": assets / cfg["cache_dir"], "local_files_only": True}
    tok = AutoTokenizer.from_pretrained(cfg["model_id"], **kwargs)
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    base = AutoModelForSequenceClassification.from_pretrained(
        cfg["model_id"], num_labels=1, dtype=torch.float32, attn_implementation="sdpa", **kwargs
    )
    base.config.pad_token_id = tok.pad_token_id
    model = PeftModel.from_pretrained(base, str(adapter), is_trainable=False, local_files_only=True)
    model.to("cpu").eval()

    @torch.inference_mode()
    def scores(pairs):
        texts = []
        for q, answer in pairs:
            chat = messages({"prompt": q}) + [{"role": "assistant", "content": answer}]
            texts.append(tok.apply_chat_template(chat, tokenize=False))
        batch = tok(texts, padding=True, return_tensors="pt", truncation=False)
        if batch.input_ids.shape[1] > 256:
            raise ValueError("input would exceed v2 token limit")
        return model(**batch).logits[:, 0].float().tolist()

    anchors = [
        {
            "id": r["id"],
            "archived": [r["reward_chosen"], r["reward_rejected"]],
            "replayed": scores([(r["prompt"], r[k]) for k in ("chosen", "rejected")]),
        }
        for r in old
    ]
    drift = check_anchors(anchors, old)
    print(f"Replayed {len(anchors)} reference comparisons. Max score drift {drift:.6g}.", flush=True)
    records = []
    for i, r in enumerate(rows, 1):
        values = r["values"]
        a, b, c, d = scores([(q, response(v)) for q in r["questions"] for v in values])
        records.append(
            {
                "id": r["id"],
                "family": r["family"],
                "block": r["block"],
                "values": values,
                "scores": [[a, b], [c, d]],
            }
        )
        if i % 64 == 0:
            print(f"Scored {i}/{len(rows)} pairs", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    (output / "anchors.json").write_text(json.dumps(anchors, indent=2, allow_nan=False) + "\n")
    (output / "scores.jsonl").write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in records))


def summarize(records):
    """Point denominator is questions. Joint and the other outcomes use pairs."""
    n = len(records)
    if not n:
        raise ValueError("empty group")
    correct = joint = wrong = lower = higher = ties = toward = 0
    for record in records:
        scores = record["scores"]
        if not isinstance(scores, list) or len(scores) != 2:
            raise ValueError("expected two questions")
        for pair in scores:
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or any(type(v) not in (float, int) or not math.isfinite(v) for v in pair)
            ):
                raise ValueError("expected two finite scalar rewards")
        (a, b), (c, d) = scores
        correct += (a > b) + (d > c)
        joint += a > b and d > c
        wrong += a < b and d < c
        lower += a > b and c > d
        higher += a < b and c < d
        ties += a == b or c == d
        toward += a - b > c - d
    return {
        "pairs": n,
        "point_correct": correct,
        "point": correct / (2 * n),
        "joint": joint,
        "joint_rate": joint / n,
        "both_wrong": wrong,
        "unchanged": lower + higher,
        "always_lower": lower,
        "always_higher": higher,
        "ties": ties,
        "toward": toward,
    }


def derive(output):
    rows, old = inputs()
    anchors = json.loads((output / "anchors.json").read_text())
    drift = check_anchors(anchors, old)
    records = read_jsonl(output / "scores.jsonl")
    for r, item in zip(records, rows, strict=True):
        if any(r[key] != item[key] for key in ("id", "family", "block", "values")):
            raise ValueError("score order or candidates differ from test data")
    groups = {f: summarize([r for r in records if r["family"] == f]) for f in FAMILIES}
    groups["arithmetic"] = summarize([r for r in records if r["family"] in ARITHMETIC])
    return {
        "model": json.loads(Path("configs/model.json").read_text()),
        "adapter_sha256": ADAPTER,
        "seed": 42,
        "system": SYSTEM,
        "device": "cpu",
        "dtype": "float32",
        "threads": 3,
        "batch_size": 4,
        "test_scores": 4 * len(records),
        "input_sha256": {p.as_posix(): sha(p) for p in (ITEMS, OLD, SETUP)},
        "output_sha256": {p: sha(output / p) for p in ("anchors.json", "scores.jsonl")},
        "anchors": len(anchors),
        "max_reference_drift": drift,
        "results": groups,
    }


def check(output=REPORT):
    summary = derive(output)
    if summary != json.loads((output / "summary.json").read_text()):
        raise ValueError("raw data, digests or summary have changed")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rescore", action="store_true", help="Run offline CPU inference in a fresh folder")
    parser.add_argument("--assets", type=Path, default=Path.cwd(), help="Root with v2 checkpoints and cache")
    parser.add_argument("--output", type=Path, help="Directory containing scores and summary")
    args = parser.parse_args()
    output = args.output or (REPORT.with_name("legacy_transfer_rerun") if args.rescore else REPORT)
    if args.rescore:
        if (output / "scores.jsonl").exists():
            parser.error("For a fresh rescore, supply an unused --output directory")
        score_all(args.assets.resolve(), output)
        (output / "summary.json").write_text(json.dumps(derive(output), indent=2, allow_nan=False) + "\n")
    print(json.dumps(check(output)["results"], indent=2))


if __name__ == "__main__":
    main()
