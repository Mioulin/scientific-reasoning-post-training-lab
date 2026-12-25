"""Auxiliary instruction-model likelihood reference, never a scalar reward checkpoint."""

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from analyze import OUT, SECTIONS, encode, save_panel
from generate import build
from lock import check, sha
from render import pair_inputs

REV = "7ae557604adf67be50417f59c2c2f167def9a775"
DIGEST = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"


def tokens(tok, q, a, value):
    conv = [{"role": "user", "content": q}]
    s = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
    s += a[: a.index(str(value))]
    full = tok.apply_chat_template(
        conv + [{"role": "assistant", "content": a}], tokenize=True, return_dict=False
    )
    ids = tok.encode(s, add_special_tokens=False) + [
        tok.convert_tokens_to_ids(c) for c in str(value)
    ]
    if full[: len(ids)] != ids or tok.decode(ids) != s + str(value):
        raise ValueError("Digit boundaries")
    return ids


@torch.inference_mode()
def run(source, device, dest):
    check()
    with (source / "model.safetensors").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != DIGEST:
            raise ValueError("Base hash")
    tok = AutoTokenizer.from_pretrained(source, local_files_only=True)
    net = (
        AutoModelForCausalLM.from_pretrained(
            source,
            dtype=torch.float32,
            local_files_only=True,
            attn_implementation="sdpa",
        )
        .eval()
        .to(device)
    )
    out = {}
    rows = list(build())
    values = {r["id"]: r["values"] for r in rows}
    meta = {
        "name": "Qwen/Qwen2.5-0.5B-Instruct",
        "revision": REV,
        "role": "digit_reference",
        "base_sha256": DIGEST,
        "device": device,
        "code_sha256": sha(__file__),
        "sections": {},
    }
    for split, style in SECTIONS:
        key = split + "_" + style
        inputs = [
            tokens(tok, q, a, values[uid][k])
            for (uid, v, j, k), q, a in pair_inputs(rows, split, style)
        ]
        groups = defaultdict(list)
        for i, x in enumerate(inputs):
            groups[len(x)].append(i)
        data = [None] * len(inputs)
        errors = []
        for size, indices in sorted(groups.items()):
            for i in range(0, len(indices), 16):
                batch = indices[i : i + 16]
                ids = torch.tensor([inputs[j] for j in batch], device=device)
                z = net(ids[:, :-1], logits_to_keep=3, use_cache=False).logits
                logps = z.log_softmax(-1).gather(-1, ids[:, -3:, None]).squeeze(-1)
                for k, val in zip(batch, logps.sum(-1).tolist(), strict=True):
                    data[k] = val
            sample = inputs[indices[0]]
            expected = 0.0
            for j in range(size - 3, size):
                z = net(
                    torch.tensor([sample[:j]], device=device),
                    logits_to_keep=1,
                    use_cache=False,
                ).logits
                expected += z[0, -1].log_softmax(-1)[sample[j]].item()
            errors.append(abs(expected - data[indices[0]]))
        if not all(0 <= e < 0.003 for e in errors):
            raise ValueError("Independent digit check")
        out[key] = data
        meta["sections"][key] = {
            "n": len(inputs),
            "errors": errors,
            "tokens_sha256": hashlib.sha256(encode(inputs)).hexdigest(),
        }
        print(key, len(inputs), max(errors), flush=True)
    save_panel(dest / "digit_reference", meta, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--device", default="mps")
    args = p.parse_args()
    run(args.source, args.device, args.out)
