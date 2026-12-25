"""Offline extraction for three frozen reward models. Stream Llama layers to bound memory."""

import hashlib
import json
import time
from collections import defaultdict

import torch
from accelerate import init_empty_weights
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForSequenceClassification
from transformers.masking_utils import create_causal_mask

from design import ROOT, digest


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
