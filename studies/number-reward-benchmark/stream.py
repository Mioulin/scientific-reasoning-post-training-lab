"""Low-memory replay for the two Llama reward models on the matched extension.

Use the same unpadded batches and the native decoder blocks, moving one set of
parameters at a time. Before saving a result, check equality to previously
archived native scores and single-example replays on two development panels.
"""

import argparse
import hashlib
import json
import platform
import time
from collections import defaultdict
from pathlib import Path

import torch
import transformers
from accelerate import init_empty_weights
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
from transformers.masking_utils import create_causal_mask

from analyze import audit, encode, put, unpack
from generate import build
from lock import ROOT, sha
from matched import frozen, items_by_arm, new_blocks
from matched_stats import DEST, read, summary
from render import MODEL_IDS, pair_inputs
from score import filecheck, tokenize
from sentence import STORE, checked

DEVICE = "mps"
DTYPE = torch.bfloat16


def add_batches(queue, tag, inputs):
    by_length = defaultdict(list)
    for j, ids in enumerate(inputs):
        by_length[len(ids)].append(j)
    for length, ii in sorted(by_length.items()):
        for start in range(0, len(ii), 8):
            indices = ii[start : start + 8]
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
def run(name, source, styles):
    fixed = checked()
    base = ROOT / "results" / name
    audit(base)
    filecheck(name, source)
    tok = AutoTokenizer.from_pretrained(
        source, local_files_only=True, trust_remote_code=False
    )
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

    original = json.loads((base / "scores.json").read_text())
    reference = json.loads((base / "manifest.json").read_text())
    sections = {}
    dev = list(build())
    for style in ("number", "sentence"):
        sections[("dev", style)] = list(pair_inputs(dev, "dev", style))
    arms = items_by_arm(list(new_blocks()))
    for style in styles:
        for arm, items in arms.items():
            sections[style, arm] = list(pair_inputs(items, "test", style))
    queue = []
    meta = {}
    for tag, entries in sections.items():
        tokens = tokenize(tok, entries)
        if len(set(map(tuple, tokens))) != len(tokens) or any(
            len(x) != len(y) for x, y in zip(tokens[::2], tokens[1::2], strict=True)
        ):
            raise ValueError("Token shape")
        meta[tag] = {
            "n": len(tokens),
            "tokens_sha256": hashlib.sha256(encode(tokens)).hexdigest(),
            "lengths": [min(map(len, tokens)), max(map(len, tokens))],
        }
        if (
            tag[0] == "dev"
            and meta[tag]["tokens_sha256"]
            != reference["sections"]["dev_" + tag[1]]["tokens_sha256"]
        ):
            raise ValueError("Token digest")
        add_batches(queue, tag, tokens)
    start = time.monotonic()
    print("batches", len(queue), flush=True)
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
    values = {tag: [None] * len(x) for tag, x in sections.items()}
    single_scores = defaultdict(dict)
    for tag, indices, single, x in queue:
        scores = net.score(net.model.norm(x))[:, -1, 0].float().tolist()
        for j, v in zip(indices, scores, strict=True):
            (single_scores[tag] if single else values[tag])[j] = v
    validation = {}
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
        if tag[0] == "dev":
            key = "dev_" + tag[1]
            expected = [
                original[key][uid][view][j][k]
                for (uid, view, j, k), _, _ in sections[tag]
            ]
            errors = [abs(a - b) for a, b in zip(v, expected, strict=True)]
            direct = reference["sections"][key]["checks"]
            val = {
                "batched": len(v),
                "different": sum(bool(y) for y in errors),
                "max_abs": max(errors),
                "identical_single_and_batch_checks": direct == checks,
            }
            validation[key] = val
            print("native check", key, val, flush=True)
            if any(errors) or checks != direct:
                raise ValueError("Native replay differs")
    if checked() != fixed:
        raise ValueError("Changed plan")
    for style in styles:
        out = (DEST if style == "number" else STORE) / name
        metadata = {
            "checkpoint": MODEL_IDS[name],
            "device": DEVICE,
            "batch_limit": 8,
            "dtype": "bfloat16",
            "lock": frozen(),
            "style": style,
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "python": platform.python_version(),
            "sections": {arm: meta[style, arm] for arm in arms},
            "execution": "layerwise",
            "code_sha256": sha(__file__),
            "native_validation": validation,
        }
        if style == "sentence":
            metadata["format_lock"] = fixed
        scores = {
            arm: unpack(items, "test", style, values[style, arm])
            for arm, items in arms.items()
        }
        put(out / "scores.json", encode(scores))
        put(out / "summary.json", encode(summary(scores)))
        put(
            out / "manifest.json",
            encode({**metadata, "scores_sha256": sha(out / "scores.json")}),
        )
        print(style, read(out)["paired_reverse"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=("sky_llama", "tulu"))
    parser.add_argument("source", type=Path)
    parser.add_argument("styles", choices=("number", "sentence"), nargs="+")
    args = parser.parse_args()
    run(args.name, args.source, args.styles)
