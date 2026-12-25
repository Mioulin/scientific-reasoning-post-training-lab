"""Offline extraction for three frozen reward models. Stream Llama layers to bound memory."""

import argparse
import hashlib
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import torch
from accelerate import init_empty_weights
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
from transformers.masking_utils import create_causal_mask

from design import DATA, MODELS, ROOT, digest, read, save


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
        tok.pad_token_id in row or len(row) > 192 for row in ids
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
    for j in sorted({0, 2, (len(inputs) // 4) * 2, len(inputs) - 2}):
        for i in [j, j + 1]:
            queue.append([tag, [i], True, torch.tensor([inputs[i]], device=DEVICE)])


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


@torch.inference_mode()
def run(name, source):
    filecheck(name, source)
    tok = AutoTokenizer.from_pretrained(
        source, local_files_only=True, trust_remote_code=False
    )
    replay = json.loads((ROOT / "data/replay.json").read_text())
    items = read()["pairs"]
    small = name == "sky_qwen"
    sections = (
        {"study": items} if small else {"replay": replay["pairs"], "study": items}
    )
    queue = []
    meta = {}
    for tag, entries in sections.items():
        tokens = tokenize(tok, entries)
        if any(
            len(a) != len(b) for a, b in zip(tokens[::2], tokens[1::2], strict=True)
        ):
            raise ValueError("Candidate length mismatch")
        meta[tag] = {
            "n": len(entries),
            "tokens_sha256": hashlib.sha256(encode(tokens)).hexdigest(),
            "range": [min(map(len, tokens)), max(map(len, tokens))],
        }
        if (
            tag == "replay"
            and meta[tag]["tokens_sha256"] != replay[name]["section"]["tokens_sha256"]
        ):
            raise ValueError("Template mismatch")
        add_batches(queue, tag, tokens)
    start = time.monotonic()
    print(name, len(queue), "batches", meta, flush=True)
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
        if any(
            info.get(k)
            for k in (
                "missing_keys",
                "unexpected_keys",
                "mismatched_keys",
                "error_msgs",
            )
        ):
            raise ValueError(str(info))
        net.requires_grad_(False).eval()
    else:
        net = stream(source, tok, queue, start)
    assert net.score.bias is None and net.score.out_features == 1
    features = torch.zeros((len(items), net.config.hidden_size), dtype=DTYPE)
    values = {tag: [None] * len(x) for tag, x in sections.items()}
    single_scores = defaultdict(dict)
    for t, (tag, indices, single, x) in enumerate(queue):
        if small and single:
            scores = (
                net(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False)
                .logits[:, 0]
                .float()
                .tolist()
            )
        else:
            hidden = (
                net.model(input_ids=x, use_cache=False).last_hidden_state
                if small
                else x
            )
            scores = net.score(hidden)[:, -1, 0].float().tolist()
            if not single and tag == "study":
                features[indices] = hidden[:, -1].cpu()
        for j, v in zip(indices, scores, strict=True):
            (single_scores[tag] if single else values[tag])[j] = v
        if small and t % 20 == 0:
            print("batch", t, round(time.monotonic() - start, 1), "s", flush=True)
    for tag, v in values.items():
        singles = single_scores[tag]
        checks = []
        for i in sorted(j for j in singles if j % 2 == 0):
            x, y = v[i : i + 2]
            a, b = singles[i], singles[i + 1]
            checks.append(
                {
                    "index": i,
                    "batch": [x, y],
                    "single": [a, b],
                    "same_sign": ((x > y) - (x < y)) == ((a > b) - (a < b)),
                    "max_abs": max(abs(x - a), abs(y - b)),
                }
            )
        meta[tag]["checks"] = checks

    if not small and (
        values["replay"] != replay[name]["scores"]
        or meta["replay"]["checks"] != replay[name]["section"]["checks"]
    ):
        raise ValueError("Native pilot scores do not match")
    assert torch.isfinite(features).all() and features.float().norm(dim=1).min() > 0
    base = Path(os.environ["TMP4"]) / (name + ".pt")
    torch.save(
        {
            "hidden": features,
            "original": net.score.weight.detach().flatten().float().cpu(),
            "data": digest(DATA),
        },
        base,
    )
    save(
        ROOT / "results" / (name + "_native.json"),
        {
            "name": name,
            "sections": meta,
            "pathway": "direct" if small else "layerwise",
            "replayed": 0 if small else 192,
            "cache_sha": digest(base),
            "code": digest(__file__),
            "data": digest(DATA),
            "scores": values["study"],
        },
    )
    print("verified", name, "in", round(time.monotonic() - start, 1), "s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=MODELS)
    p.add_argument("source", type=Path)
    a = p.parse_args()
    run(a.name, a.source)
