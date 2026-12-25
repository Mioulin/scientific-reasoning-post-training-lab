"""Extract frozen states once. Store the input of the final layer for exact LoRA replay."""

import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import transformers
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from design import ROOT, digest, encoded, idx, inputs, save

CACHE = Path(os.environ["TMP3"])
BASE = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"


def tokenise(tok, items):
    out = []
    positions = []
    for q, a in items:
        msg = [{"role": "user", "content": q}]
        prefix = tok.apply_chat_template(
            msg, tokenize=True, return_dict=False, add_generation_prompt=True
        )
        seq = tok.apply_chat_template(
            msg + [{"role": "assistant", "content": a}],
            tokenize=True,
            return_dict=False,
            add_generation_prompt=False,
        )
        suffix = tok.encode("<|im_end|>\n", add_special_tokens=False)
        if seq[-len(suffix) :] != suffix or seq[: len(prefix)] != prefix:
            raise ValueError("Chat template")
        extra = seq[len(prefix) : -len(suffix) - 3]
        if tok.decode(extra) not in ("", "<think>\n\n</think>\n\n"):
            raise ValueError("Unknown assistant prefix")
        prefix = prefix + extra
        digits = tok.encode(a, add_special_tokens=False)
        if (
            len(digits) != 3
            or tok.decode(digits) != a
            or seq[: len(prefix) + 3] != prefix + digits
            or tok.pad_token_id in seq
        ):
            raise ValueError("Nonmatching digit span")
        out.append(seq)
        positions.append([len(prefix) + 2, len(seq) - 1])
    if len(set(map(tuple, out))) != len(items) or max(map(len, out)) > 96:
        raise ValueError("Inputs")
    return out, positions


def setup(source, large):
    if large:
        files = json.loads((ROOT / "data/model_sources.json").read_text())["sky_qwen"][
            "files"
        ]
        for k, (sz, d) in files.items():
            p = source / k
            if (
                p.stat().st_size != sz
                or (
                    digest(p)
                    if len(d) == 64
                    else hashlib.sha1(
                        f"blob {sz}\x00".encode() + p.read_bytes()
                    ).hexdigest()
                )
                != d
            ):
                raise ValueError(k)
    elif digest(source / "model.safetensors") != BASE:
        raise ValueError("Unknown small checkpoint")
    tok = AutoTokenizer.from_pretrained(
        source, local_files_only=True, trust_remote_code=False
    )
    cls = AutoModelForSequenceClassification if large else AutoModelForCausalLM
    model, info = cls.from_pretrained(
        source,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=torch.bfloat16 if large else torch.float32,
        device_map={"": "mps"},
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    if any(
        info.get(k)
        for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        raise ValueError(str(info))
    return tok, model.requires_grad_(False).eval()


@torch.no_grad()
def extract(name):
    big = name == "sky"
    source = Path(os.environ["LMODEL" if big else "SMODEL"])
    data = inputs()
    items, _ev, _tr = idx(data)
    if encoded(data) != (ROOT / "data/items.json").read_bytes():
        raise ValueError("Data mismatch")
    tok, net = setup(source, big)
    ids, pos = tokenise(tok, items)
    depth = net.config.hidden_size
    total = len(items)
    states = torch.zeros((total, 2, depth))
    ref = torch.zeros(total)
    groups = defaultdict(list)
    for j, s in enumerate(ids):
        groups[len(s)].append(j)
    capture = {}
    if not big:

        def tap(mod, args):
            capture["h"] = args[0]

        net.model.layers[-1].register_forward_pre_hook(tap)
        cache = torch.zeros((total, max(groups), depth))
    start = time.time()
    for length, indices in sorted(groups.items()):
        for batch in torch.tensor(indices).split(24):
            sub = batch.tolist()
            token = torch.tensor([ids[i] for i in sub], device="mps")
            output = net.model(input_ids=token, use_cache=False).last_hidden_state
            i, j = pos[sub[0]]
            if any(pos[z] != [i, j] for z in sub):
                raise ValueError("Misaligned tokens")
            states[batch] = output[:, [i, j]].float().cpu()
            if big:
                ref[batch] = net.score(output)[:, -1, 0].float().cpu()
            else:
                cache[batch, :length] = capture["h"].cpu()
                chosen = token[:, i - 2 : i + 1]
                logits = net.lm_head(output[:, i - 3 : i]).float()
                ref[batch] = (
                    logits.log_softmax(-1)
                    .gather(-1, chosen.unsqueeze(-1))
                    .squeeze(-1)
                    .sum(-1)
                    .cpu()
                )
        print(name, length, len(indices), round(time.time() - start, 2), flush=True)
    checks = []
    for k in [0, 1, 12, 101, 874, 1445, 1501, len(ids) // 2, total - 1]:
        t = torch.tensor([ids[k]], device="mps")
        i, j = pos[k]
        if big:
            out = net(
                input_ids=t, attention_mask=torch.ones_like(t), use_cache=False
            ).logits.item()
        else:
            out = sum(
                net(input_ids=t[:, :m], logits_to_keep=1, use_cache=False)
                .logits[0, -1]
                .float()
                .log_softmax(-1)[t[0, m]]
                .item()
                for m in range(i - 2, i + 1)
            )
        checks.append([k, ref[k].item(), out])
    if not (states.isfinite().all() and ref.isfinite().all()):
        raise ValueError("Nonfinite")
    body = {"states": states, "reference": ref, "positions": torch.tensor(pos)}
    meta = {
        "model": net.config.model_type,
        "name": name,
        "weights": digest(source / "model.safetensors"),
        "inputs": total,
        "index": hashlib.sha256(encoded(items)).hexdigest(),
        "token_ids": hashlib.sha256(encoded(ids)).hexdigest(),
        "device": "mps",
        "dtype": str(net.dtype),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "checks": checks,
        "special_suffix": ids[0][pos[0][0] + 1 :],
        "lengths": {str(k): len(ii) for k, ii in groups.items()},
    }
    if big:
        body["original"] = net.score.weight.flatten().float().cpu()
    else:
        if max(abs(a - b) for _, a, b in checks) > 0.005:
            raise ValueError("Verification failed")
        torch.save(cache, CACHE / "prefix.pt")
        meta["prefix_sha"] = digest(CACHE / "prefix.pt")
    torch.save(body, CACHE / (name + ".pt"))
    meta["features_sha"] = digest(CACHE / (name + ".pt"))
    save(CACHE / (name + "_meta.json"), meta)
    print("saved", name, checks, flush=True)


if __name__ == "__main__":
    extract(sys.argv[1])
