"""Offline extraction for three frozen reward models. Stream Llama layers to bound memory."""

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from accelerate import init_empty_weights
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
from transformers.masking_utils import create_causal_mask

from design import DATA, MODELS, ROOT, digest, inputs, save


def encode(obj):
    return (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def filecheck(name, source):
    spec = json.loads((ROOT / "data/model_sources.json").read_text())[name]
    for file, (sz, d) in spec["files"].items():
        p = source / file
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
            raise ValueError(file)


def tokenize(tok, pairs):
    ids = [
        tok.apply_chat_template(
            [{"role": "user", "content": q}, {"role": "assistant", "content": a}],
            tokenize=True,
            return_dict=False,
            add_generation_prompt=False,
        )
        for q, a in pairs
    ]
    if len(set(map(tuple, ids))) != len(ids) or any(
        tok.pad_token_id in row or len(row) > 512 for row in ids
    ):
        raise ValueError("Inputs")
    return ids


DEVICE = "mps"
DTYPE = torch.bfloat16


def add_batches(queue, tag, inputs):
    by_length = defaultdict(list)
    for j, ids in enumerate(inputs):
        by_length[len(ids)].append(j)
    for length, ii in sorted(by_length.items()):
        bs = 8 if tag == "replay" else 48
        for start in range(0, len(ii), bs):
            indices = ii[start : start + bs]
            queue.append(
                [
                    tag,
                    indices,
                    False,
                    torch.tensor([inputs[j] for j in indices], device=DEVICE),
                ]
            )


def release(module):
    torch.mps.synchronize()
    module.to_empty(device="meta")
    torch.mps.empty_cache()


@torch.inference_mode()
def stream(source, tok, queue, start):
    cfg = AutoConfig.from_pretrained(
        source, local_files_only=True, trust_remote_code=False
    )
    if cfg.pad_token_id is None:
        cfg.pad_token_id = tok.pad_token_id
    if (
        cfg.pad_token_id != tok.pad_token_id
        or cfg.num_labels != 1
        or cfg.model_type != "llama"
    ):
        raise ValueError("Model configuration")
    with init_empty_weights(include_buffers=False):
        net = AutoModelForSequenceClassification.from_config(
            cfg, dtype=DTYPE, attn_implementation="sdpa"
        )
    net.requires_grad_(False).eval()
    mapping = json.loads((source / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    if set(mapping) != set(net.state_dict()):
        raise ValueError("Checkpoint fields")
    used = set()

    def load(module, prefix):
        state = {}
        for key in module.state_dict():
            path = prefix + "." + key
            with safe_open(source / mapping[path], framework="pt", device="cpu") as f:
                state[key] = f.get_tensor(path).to(DEVICE, dtype=DTYPE)
            used.add(path)
        module.load_state_dict(state, strict=True, assign=True)

    load(net.model.embed_tokens, "model.embed_tokens")
    for it in queue:
        it[3] = net.model.embed_tokens(it[3])
    release(net.model.embed_tokens)
    rotary = net.model.rotary_emb.to(DEVICE)
    contexts = {}
    for _, _, single, h in queue:
        key = h.shape[:2], single
        if key not in contexts:
            pos = torch.arange(h.shape[1], device=DEVICE).unsqueeze(0)
            attn = (
                torch.ones(h.shape[:2], dtype=torch.long, device=DEVICE)
                if single
                else None
            )
            mask = create_causal_mask(
                config=net.config,
                inputs_embeds=h,
                attention_mask=attn,
                past_key_values=None,
                position_ids=pos,
            )
            contexts[key] = pos, rotary(h, position_ids=pos), mask
    for i, layer in enumerate(net.model.layers):
        load(layer, f"model.layers.{i}")
        for it in queue:
            h = it[3]
            pos, emb, mask = contexts[h.shape[:2], it[2]]
            it[3] = layer(
                h,
                attention_mask=mask,
                position_ids=pos,
                position_embeddings=emb,
                past_key_values=None,
                use_cache=False,
            )
        release(layer)
        print(
            "layer",
            i,
            round(time.monotonic() - start, 1),
            "s",
            round(torch.mps.driver_allocated_memory() / 1e9, 2),
            "GB MPS",
            flush=True,
        )
    load(net.model.norm, "model.norm")
    load(net.score, "score")
    if used != set(mapping):
        raise ValueError("Missing weights")
    for it in queue:
        it[3] = net.model.norm(it[3])
    return net


class BoundedQueue(list):
    """Bound the number of Metal command buffers in flight on the shared machine."""

    def __iter__(self):
        for n, batch in enumerate(super().__iter__(), 1):
            yield batch
            if n % 6 == 0:
                torch.mps.synchronize()
                if torch.mps.driver_allocated_memory() > 6_000_000_000:
                    torch.mps.empty_cache()


def groups(queue, ids, pad):
    order = sorted(range(len(ids)), key=lambda j: len(ids[j]))
    for k in range(0, len(order), 32):
        ix = order[k : k + 32]
        length = ((max(len(ids[j]) for j in ix) + 15) // 16) * 16
        padded = [ids[j] + [pad] * (length - len(ids[j])) for j in ix]
        queue.append(["study", ix, False, torch.tensor(padded, device=DEVICE)])


def gather(z, idx, tokens):
    # Causal SDPA cannot attend to pads appended AFTER the scored token.
    pos = torch.tensor([len(tokens[j]) - 1 for j in idx], device=z.device)
    assert z.size(0) == len(idx) and max(len(tokens[j]) for j in idx) <= z.size(1)
    return z[torch.arange(len(idx), device=z.device), pos]


@torch.inference_mode()
def run(name, source, fmt, test):
    torch.set_num_threads(1)
    tok = AutoTokenizer.from_pretrained(
        source, local_files_only=True, trust_remote_code=False
    )
    pairs = inputs(fmt)
    ids = tokenize(tok, pairs)
    nt = sum(map(len, ids))
    print(name, fmt, len(ids), nt, max(map(len, ids)), flush=True)
    if test:
        return
    filecheck(name, source)
    begin = time.monotonic()
    small = name == "sky_qwen"
    queue = BoundedQueue()
    if small:
        add_batches(queue, "study", ids)
    else:
        groups(queue, ids, tok.pad_token_id)
    spot = [
        10 * k + offset
        for k in [0, 30, 65, 98, 113, 118, 127]
        for offset in [0, 4, 5, 9]
    ]
    for j in spot:
        queue.append(["study", [j], True, torch.tensor([ids[j]], device=DEVICE)])
    print(
        "batches",
        len(queue),
        "padded",
        sum(x.numel() for _, _, _, x in queue),
        flush=True,
    )
    if small:
        net, info = AutoModelForSequenceClassification.from_pretrained(
            source,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            dtype=DTYPE,
            device_map={"": DEVICE},
            attn_implementation="sdpa",
            output_loading_info=True,
        )
        assert not any(
            info.get(k)
            for k in [
                "missing_keys",
                "unexpected_keys",
                "mismatched_keys",
                "error_msgs",
            ]
        )
        net.requires_grad_(False).eval()
    else:
        net = stream(source, tok, queue, begin)
    assert net.score.bias is None
    w = net.score.weight.flatten().cpu().double()
    hidden = torch.zeros((len(ids), len(w)), dtype=DTYPE)
    native = torch.full((len(ids),), float("nan"))
    singles = {}
    for b, (_, ix, solo, x) in enumerate(queue):
        if solo:
            z = (
                net(
                    input_ids=x, attention_mask=torch.ones_like(x), use_cache=False
                ).logits[0, 0]
                if small
                else net.score(x)[0, -1, 0]
            )
            singles[ix[0]] = float(z)
            continue
        y = net.model(input_ids=x, use_cache=False).last_hidden_state if small else x
        hidden[ix] = gather(y, ix, ids).cpu()
        native[ix] = gather(net.score(y), ix, ids).flatten().float().cpu()
        if small and b % 30 == 0:
            print("batch", b, round(time.monotonic() - begin, 1), flush=True)
    high = hidden.double() @ w
    assert (
        (hidden.float().norm(dim=1) > 0).all()
        and torch.isfinite(high).all()
        and torch.isfinite(native).all()
    )
    samples = [
        {"index": j, "single": singles[j], "batch": float(native[j])} for j in spot
    ]
    output = ROOT / "results" / (name + ("_" + fmt if fmt != "number" else "") + ".npz")
    np.savez_compressed(
        output,
        scores=high.numpy().reshape(-1, 2, 5),
        native=native.numpy().reshape(-1, 2, 5),
    )
    meta = {
        "model": name,
        "response": fmt,
        "token_sha256": hashlib.sha256(encode(ids)).hexdigest(),
        "inputs": len(ids),
        "tokens": nt,
        "max_tokens": max(map(len, ids)),
        "samples": samples,
        "source": digest(DATA / "model_sources.json"),
        "design": digest(DATA / "design.json"),
        "input_hash": digest(DATA / (fmt + "_inputs.json")),
        "script": digest(__file__),
        "archive": digest(output),
        "seconds": round(time.monotonic() - begin, 2),
    }
    save(output.with_suffix(".json"), meta)
    print(
        "saved",
        output.name,
        "seconds",
        meta["seconds"],
        "singletons agree",
        sum(x["batch"] == x["single"] for x in samples),
        len(samples),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=MODELS)
    p.add_argument("source", type=Path)
    p.add_argument(
        "--fmt", choices=["number", "word", "letter", "worked"], default="number"
    )
    p.add_argument("--test", action="store_true")
    opt = p.parse_args()
    run(opt.model, opt.source, opt.fmt, opt.test)
