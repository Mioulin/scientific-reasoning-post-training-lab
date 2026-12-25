"""Score whole comparisons with a pinned, frozen, scalar classification reward model."""

import argparse
import hashlib
import json
import math
import platform
import time
from collections import defaultdict
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from analyze import OUT, SECTIONS, audit, encode, save_panel
from generate import build
from lock import ROOT, check, sha
from render import MODEL_IDS, pair_inputs
from verify_items import load, verify


def filecheck(name, source):
    ref = json.loads((ROOT / "data/models.json").read_text())[name]
    assert (ref["id"], ref["revision"]) == MODEL_IDS[name]
    for f, expected in ref["files"].items():
        p = source / f
        if not p.exists():
            raise FileNotFoundError(p)
        size, digest = expected
        if p.stat().st_size != size:
            raise ValueError(f)
        if len(digest) == 64:
            with p.open("rb") as reader:
                actual = hashlib.file_digest(reader, "sha256").hexdigest()
        else:
            actual = hashlib.sha1(
                f"blob {size}\x00".encode() + p.read_bytes()
            ).hexdigest()
        if actual != digest:
            raise ValueError(f"Mismatch {f}")


def fetch(name):
    from huggingface_hub import snapshot_download

    repo, rev = MODEL_IDS[name]
    return Path(
        snapshot_download(
            repo,
            revision=rev,
            token=False,
            allow_patterns=list(
                json.loads((ROOT / "data/models.json").read_text())[name]["files"]
            ),
        )
    )


def tokenize(tok, entries):
    out = []
    for _, q, a in entries:
        msgs = [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
        ids = tok.apply_chat_template(
            msgs, tokenize=True, return_dict=False, add_generation_prompt=False
        )
        if not ids or len(ids) > 192 or tok.pad_token_id in ids:
            raise ValueError("Invalid unpadded input")
        if not out:
            raw = tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False
            )
            if ids != tok.encode(raw, add_special_tokens=False):
                raise ValueError("Chat rendering discrepancy")
        out.append(ids)
    return out


@torch.inference_mode()
def score_section(model, inputs, batch, device):
    by_length = defaultdict(list)
    for i, t in enumerate(inputs):
        by_length[len(t)].append(i)
    scores = [None] * len(inputs)
    start = time.monotonic()
    # No padding, no truncation. Each token belongs to a complete conversation.
    for length, indices in sorted(by_length.items()):
        for k in range(0, len(indices), batch):
            subset = indices[k : k + batch]
            tokens = torch.tensor([inputs[i] for i in subset], device=device)
            result = model(input_ids=tokens, use_cache=False).logits
            if result.shape != (len(subset), 1):
                raise ValueError("Expected one scalar")
            for i, value in zip(subset, result[:, 0].float().tolist(), strict=True):
                if not math.isfinite(value):
                    raise ValueError("Nonfinite model output")
                scores[i] = value
        if len(inputs) > 500:
            print(
                "length",
                length,
                "count",
                len(indices),
                "seconds",
                round(time.monotonic() - start, 1),
                flush=True,
            )
    # Recheck four comparisons without a batch and with explicit masks.
    starts = sorted({0, 2, (len(inputs) // 4) * 2, len(inputs) - 2})
    checks = []
    for j in starts:
        direct = []
        for i in (j, j + 1):
            token = torch.tensor([inputs[i]], device=device)
            direct.append(
                model(
                    input_ids=token,
                    attention_mask=torch.ones_like(token),
                    use_cache=False,
                ).logits.item()
            )
        if not all(math.isfinite(s) for s in direct):
            raise ValueError("Bad replay")
        paired = scores[j : j + 2]
        checks.append(
            {
                "index": j,
                "batch": paired,
                "single": direct,
                "max_abs": max(abs(a - b) for a, b in zip(direct, paired, strict=True)),
                "same_sign": ((paired[0] > paired[1]) - (paired[0] < paired[1]))
                == ((direct[0] > direct[1]) - (direct[0] < direct[1])),
            }
        )
    return scores, checks


def evaluate(name, source, device, batch, dtype, out):
    lock = check()
    verify(load())
    items = list(build())
    filecheck(name, source)
    tok = AutoTokenizer.from_pretrained(
        source, local_files_only=True, trust_remote_code=False
    )
    if tok.pad_token_id is None:
        raise ValueError("Missing pad token")
    print(name, device, dtype, "loading", flush=True)
    model, info = AutoModelForSequenceClassification.from_pretrained(
        source,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=getattr(torch, dtype),
        attn_implementation="sdpa",
        device_map={"": device},
        output_loading_info=True,
    )
    if any(
        info.get(k)
        for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        raise ValueError(f"Unexpected checkpoint fields {info}")
    model.requires_grad_(False).eval()
    if model.config.num_labels != 1:
        raise ValueError("Multiple outputs")
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tok.pad_token_id
    if model.config.pad_token_id != tok.pad_token_id:
        raise ValueError("Pad mismatch")
    meta = {
        "role": "external_reward_model",
        "name": name,
        "checkpoint": MODEL_IDS[name],
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "python": platform.python_version(),
        "device": device,
        "dtype": dtype,
        "batch_limit": batch,
        "pad_id": tok.pad_token_id,
        "tokenizer": type(tok).__name__,
        "model": type(model).__name__,
        "code_sha256": sha(__file__),
        "sources_sha256": sha(ROOT / "data/models.json"),
        "sections": {},
    }
    scalars = {}
    for split, style in SECTIONS:
        key = f"{split}_{style}"
        entries = list(pair_inputs(items, split, style))
        inputs = tokenize(tok, entries)
        ids_sha = hashlib.sha256(encode(inputs)).hexdigest()
        if len(set(map(tuple, inputs))) != len(inputs):
            raise ValueError("Identical tokenized cases")
        for left, right in zip(inputs[::2], inputs[1::2], strict=True):
            if len(left) != len(right):
                raise ValueError("Candidate length mismatch")
        scores, checks = score_section(model, inputs, batch, device)
        meta["sections"][key] = {
            "n": len(inputs),
            "tokens_sha256": ids_sha,
            "lengths": [min(map(len, inputs)), max(map(len, inputs))],
            "first_end_ids": inputs[0][-4:],
            "checks": checks,
        }
        print(
            key,
            len(scores),
            "native checks",
            sum(c["same_sign"] for c in checks),
            "/",
            len(checks),
            flush=True,
        )
        scalars[key] = scores
    if check() != lock:
        raise RuntimeError("Changed study")
    save_panel(out / name, meta, scalars)
    result = audit(out / name)
    print(
        name,
        result["qualifies"],
        result["test_number"]["groups"]["arithmetic"]["delta"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=MODEL_IDS)
    p.add_argument("--source", type=Path)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--device", choices=["mps", "cuda", "cpu"], default="mps")
    p.add_argument(
        "--dtype", choices=["bfloat16", "float32", "float16"], default="bfloat16"
    )
    p.add_argument("--batch", type=int, default=16)
    args = p.parse_args()
    evaluate(
        args.name,
        args.source or fetch(args.name),
        args.device,
        args.batch,
        args.dtype,
        args.out,
    )
