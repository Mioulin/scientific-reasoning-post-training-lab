"""Equal-length candidate log probabilities from the unchanged Qwen instruction model."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from .data import response
from .pair_design import ROOT, save, settings, sha
from .pairs import FAMILIES, encode
from .tag_items import TAG_FILE, generate_tags, prompts

OUT = ROOT / "likelihood"
SUMMARY = Path("reports/pairs/likelihood.json")


def examples():
    cfg, items = settings()
    tags = list(generate_tags())
    if encode(tags) != TAG_FILE.read_bytes():
        raise ValueError("Different tag items")
    return cfg, [r for r in items if r["split"] == "test"] + tags


def views(r):
    return list(prompts(r)) if r["split"] == "tag" else [r["questions"]]


def digit_tokens(tokenizer, cfg, q, value):
    conv = [{"role": "system", "content": cfg["system"]}, {"role": "user", "content": q}]
    start = tokenizer.apply_chat_template(conv, tokenize=False, add_generation_prompt=True) + '{"answer":'
    full = tokenizer.apply_chat_template(
        conv + [{"role": "assistant", "content": response(value)}], tokenize=False
    )
    digits = [tokenizer.convert_tokens_to_ids(s) for s in str(value)]
    ids = tokenizer.encode(start, add_special_tokens=False) + digits
    if (
        len(digits) != 3
        or tokenizer.encode(full, add_special_tokens=False)[: len(ids)] != ids
        or tokenizer.decode(ids) != start + str(value)
    ):
        raise ValueError("Expected three separate answer digits aligned with the full chat")
    return ids


def infer(cache, device, cfg, rows):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .pair_model import BASE_HASH

    spec = json.loads(Path("configs/model.json").read_text())
    path = Path(cache) / ("models--" + spec["model_id"].replace("/", "--")) / "snapshots" / spec["revision"]
    if sha(path / "model.safetensors") != BASE_HASH:
        raise ValueError("Base weights changed")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    net = (
        AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, dtype=torch.float32, attn_implementation="sdpa"
        )
        .eval()
        .to(device)
    )
    by_length = defaultdict(list)
    for r in rows:
        for view in views(r):
            for question in view:
                for value in r["values"]:
                    ids = digit_tokens(tokenizer, cfg, question, value)
                    by_length[len(ids)].append(((question, value), ids))
    output, errors = {}, []
    with torch.inference_mode():
        for length, seqs in sorted(by_length.items()):
            for i in range(0, len(seqs), 16):
                batch = seqs[i : i + 16]
                tokens = torch.tensor([v for _, v in batch], device=device)
                logits = net(tokens[:, :-1], logits_to_keep=3, use_cache=False).logits
                logp = logits.log_softmax(dim=-1).gather(-1, tokens[:, -3:, None]).squeeze(-1)
                for (key, _), value in zip(batch, logp.sum(dim=-1).tolist(), strict=True):
                    output[key] = value
            # Independent next-token calls with no future input, for one example per length.
            key, ids = seqs[0]
            check = 0.0
            for j in range(length - 3, length):
                raw = net(torch.tensor([ids[:j]], device=device), logits_to_keep=1, use_cache=False).logits
                check += raw[0, -1].log_softmax(dim=-1)[ids[j]].item()
            errors.append(abs(output[key] - check))
            print(length, len(seqs), len(output), errors[-1], flush=True)
    if max(errors) > 0.003:
        raise ValueError("Digit check failed")
    return output, {
        "device": device,
        "model": spec["model_id"],
        "revision": spec["revision"],
        "base_sha256": BASE_HASH,
        "source_sha256": sha(__file__),
        "abs_errors": errors,
        "count": len(output),
        "items_sha256": cfg["items_sha256"],
        "tags_sha256": sha(TAG_FILE),
    }


def run(cache, device):
    cfg, rows = examples()
    scores, meta = infer(cache, device, cfg, rows)
    out = [
        {"id": r["id"], "scores": [[[scores[q, v] for v in r["values"]] for q in view] for view in views(r)]}
        for r in rows
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "scores.jsonl"
    payload = encode(out)
    if p.exists() and p.read_bytes() != payload:
        raise FileExistsError("Use a clean run directory")
    p.write_bytes(payload)
    save(OUT / "manifest.json", {**meta, "scores_sha256": sha(p)})
    save(SUMMARY, analyze())


def analyze():
    cfg, rows = examples()
    p = OUT / "scores.jsonl"
    m = json.loads((OUT / "manifest.json").read_text())
    if (
        m["source_sha256"] != sha(__file__)
        or m["scores_sha256"] != sha(p)
        or m["count"] != 4608
        or m["items_sha256"] != cfg["items_sha256"]
        or m["tags_sha256"] != sha(TAG_FILE)
        or not m["abs_errors"]
        or not all(0 <= x <= 0.003 for x in m["abs_errors"])
    ):
        raise ValueError("Invalid reference or hash")
    result = defaultdict(list)
    for r, line in zip(rows, p.read_bytes().splitlines(), strict=True):
        obj = json.loads(line)
        if obj["id"] != r["id"] or len(obj["scores"]) != len(views(r)):
            raise ValueError("Unexpected ID or layout")
        margins = []
        for view in obj["scores"]:
            if len(view) != 2 or any(not math.isfinite(v) or v > 0 for pair in view for v in pair):
                raise ValueError("Invalid log probability")
            margins.append([a - b for a, b in view])
        a, b = margins[0]
        values = {
            "point": (int(a > 0) + int(b < 0)) / 2,
            "joint": int(a > 0 > b),
            "ties": int(a == 0 or b == 0),
        }
        tag = r["split"] == "tag"
        if tag:
            (_, (p0, p1), (x0, x1), (y0, y1)) = margins
            values.update(
                neutral=((p0 > 0) + (p1 < 0)) / 2,
                matched=((x0 > 0) + (y1 < 0)) / 2,
                wrong=((y0 > 0) + (x1 < 0)) / 2,
                follows=((x0 > 0 > y0) + (x1 > 0 > y1)) / 2,
                reverse=((x0 < 0 < y0) + (x1 < 0 < y1)) / 2,
            )
        group = FAMILIES[:3] + (("sum",) if tag else ())
        result[r["split"] + "_" + r["family"]].append(values)
        if r["family"] in group:
            result[r["split"] + "_arithmetic"].append(values)
    return {
        name: {"pairs": len(data), **{k: sum(t[k] for t in data) / len(data) for k in data[0]}}
        for name, data in result.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--cache", default=".cache/huggingface")
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.run:
        run(args.cache, args.device)
    stats = analyze()
    if stats != json.loads(SUMMARY.read_text()):
        raise ValueError("Summary disagrees with scores")
    print(stats["test_arithmetic"], stats["tag_arithmetic"])
