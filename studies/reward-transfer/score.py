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

from design import DATA, MODELS, ROOT, digest, get, save
from panels import panels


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


def batches(tokens, small):
    sections = []
    start = 0
    tot = 0
    for j, t in enumerate(tokens):
        if not small and j % 2 == 0 and tot >= 260000:
            sections.append((start, j))
            start = j
            tot = 0
        tot += len(t)
    sections.append((start, len(tokens)))
    return sections


def input_check(name, path):
    items, d = panels()
    tok = AutoTokenizer.from_pretrained(
        path, local_files_only=True, trust_remote_code=False
    )
    tokens = tokenize(tok, items)
    mismatches = sum(
        len(tokens[a]) != len(tokens[b])
        for panel in d["panels"]
        for a, b in panel["views"].values()
    )
    profiling = {
        "token_hash": hashlib.sha256(encode(tokens)).hexdigest(),
        "inputs": len(items),
        "tokens": sum(map(len, tokens)),
        "range": [min(map(len, tokens)), max(map(len, tokens))],
        "unequal_length_pairs": mismatches,
        "chunks": batches(tokens, name == "sky_qwen"),
    }
    print(name, profiling, flush=True)
    return tokens, profiling, d, tok


@torch.inference_mode()
def run(name, path, only_test):
    torch.set_num_threads(1)
    tokens, profile, d, tok = input_check(name, path)
    if only_test:
        return
    filecheck(name, path)
    delta_path = DATA / (name + "_updates.npz")
    assert digest(delta_path) == get(delta_path.with_suffix(".json"))["sha256"]
    with np.load(delta_path, allow_pickle=False) as f:
        delta = torch.from_numpy(f["updates"])
    small = name == "sky_qwen"
    samples = []
    for domain in ["gsm", "math", "science"]:
        subset = [
            (b, p)
            for b, p in zip(get(DATA / "items.json"), d["panels"], strict=True)
            if b["domain"] == domain
        ]
        for step, view in enumerate(("gold", "wrong", "gold", "wrong")):
            _, p = subset[step * len(subset) // 4]
            samples.append(p["views"][view])
    originals = torch.zeros((len(tokens), delta.shape[1]), dtype=DTYPE)
    native = torch.full((len(tokens),), float("nan"))
    single = {}
    replay = get(DATA / "replay.json")
    recheck = [None] * len(replay["pairs"])
    t0 = time.monotonic()
    for it, (first, last) in enumerate(profile["chunks"]):
        queue = []
        if it == 0 and not small:
            old = tokenize(tok, replay["pairs"])
            if (
                hashlib.sha256(encode(old)).hexdigest()
                != replay[name]["section"]["tokens_sha256"]
            ):
                raise ValueError("Pilot template")
            add_batches(queue, "replay", old)
        add_batches(queue, "study", tokens[first:last])
        for pair in samples:
            for j in pair:
                if first <= j < last:
                    queue.append(
                        [
                            "study",
                            [j - first],
                            True,
                            torch.tensor([tokens[j]], device=DEVICE),
                        ]
                    )
        print(name, "chunk", it + 1, "batches", len(queue), flush=True)
        if small:
            net, info = AutoModelForSequenceClassification.from_pretrained(
                path,
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
                dtype=DTYPE,
                device_map={"": DEVICE},
                attn_implementation="sdpa",
                output_loading_info=True,
            )
            if any(
                info.get(k)
                for k in [
                    "missing_keys",
                    "unexpected_keys",
                    "mismatched_keys",
                    "error_msgs",
                ]
            ):
                raise ValueError(str(info))
            net.requires_grad_(False).eval()
        else:
            net = stream(path, tok, queue, t0)
        assert net.score.bias is None
        w = net.score.weight.flatten().cpu().double()
        if it == 0:
            weight = w
        else:
            assert torch.equal(w, weight)
        for b, (tag, idx, solo, x) in enumerate(queue):
            if small and solo:
                scores = (
                    net(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False)
                    .logits[:, 0]
                    .float()
                    .cpu()
                )
            else:
                hidden = (
                    net.model(input_ids=x, use_cache=False).last_hidden_state
                    if small
                    else x
                )
                scores = net.score(hidden)[:, -1, 0].float().cpu()
            if tag == "replay":
                for j, v in zip(idx, scores.tolist(), strict=True):
                    recheck[j] = v
            elif solo:
                single[idx[0] + first] = scores.item()
            else:
                ii = [first + j for j in idx]
                originals[ii] = hidden[:, -1].cpu()
                native[ii] = scores
            if small and b % 20 == 0:
                print(name, b, round(time.monotonic() - t0, 1), flush=True)
        if not small and recheck != replay[name]["scores"]:
            raise ValueError("Pilot reference mismatch")
        del net, queue, x, hidden
        torch.mps.synchronize()
        torch.mps.empty_cache()
    results = originals.double() @ (weight + delta).T
    assert (
        torch.isfinite(results).all()
        and (originals.float().norm(dim=1) > 0).all()
        and torch.isfinite(native).all()
    )
    checks = []
    for i, j in samples:
        a, b = float(native[i]), float(native[j])
        c, e = single[i], single[j]
        checks.append(
            {
                "pair": [i, j],
                "batched": [a, b],
                "single": [c, e],
                "agree": bool(np.sign(a - b) == np.sign(c - e)),
            }
        )
    dest = ROOT / "results" / (name + ".npz")
    dest.parent.mkdir(exist_ok=True)
    np.savez_compressed(
        dest, scores=results.T.contiguous().numpy(), native=native.numpy()
    )
    save(
        dest.with_suffix(".json"),
        {
            "name": name,
            "scores": digest(dest),
            "updates": digest(delta_path),
            "profile": profile,
            "samples": checks,
            "replayed": 0 if small else len(recheck),
            "inputs": digest(DATA / "indices.json"),
            "code": digest(__file__),
            "seconds": round(time.monotonic() - t0, 2),
        },
    )
    print("verified", name, round(time.monotonic() - t0, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=MODELS)
    p.add_argument("path", type=Path)
    p.add_argument("--test", action="store_true")
    opt = p.parse_args()
    run(opt.name, opt.path, opt.test)
