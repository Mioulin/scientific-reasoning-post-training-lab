"""Score the four matched tasks at fixed revisions, separate from primary results."""

import argparse
import hashlib
import platform
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from analyze import encode, put, unpack
from lock import sha
from matched import ARMS, frozen, items_by_arm, new_blocks
from matched_stats import DEST, read, summary
from render import MODEL_IDS, pair_inputs
from score import fetch, filecheck, score_section, tokenize


def run(name, source, device, batch, dest):
    lock = frozen()
    filecheck(name, source)
    tok = AutoTokenizer.from_pretrained(
        source, local_files_only=True, trust_remote_code=False
    )
    model, info = AutoModelForSequenceClassification.from_pretrained(
        source,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        use_safetensors=True,
        attn_implementation="sdpa",
        device_map={"": device},
        output_loading_info=True,
    )
    if any(
        info.get(k)
        for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        raise ValueError(str(info))
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tok.pad_token_id
    if (
        tok.pad_token_id is None
        or tok.pad_token_id != model.config.pad_token_id
        or model.config.num_labels != 1
    ):
        raise ValueError("model settings")
    model.requires_grad_(False).eval()
    arms = items_by_arm(list(new_blocks()))
    meta = {
        "checkpoint": MODEL_IDS[name],
        "device": device,
        "batch_limit": batch,
        "dtype": "bfloat16",
        "lock": lock,
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "python": platform.python_version(),
        "sections": {},
    }
    scores = {}
    for arm in ARMS:
        entries = list(pair_inputs(arms[arm], "test"))
        tokens = tokenize(tok, entries)
        if (
            len(tokens) != 640
            or len(set(map(tuple, tokens))) != len(tokens)
            or any(
                len(a) != len(b) for a, b in zip(tokens[::2], tokens[1::2], strict=True)
            )
        ):
            raise ValueError("Missing or unequal input")
        values, checks = score_section(model, tokens, batch, device)
        meta["sections"][arm] = {
            "n": len(tokens),
            "checks": checks,
            "tokens_sha256": hashlib.sha256(encode(tokens)).hexdigest(),
            "lengths": [min(map(len, tokens)), max(map(len, tokens))],
        }
        scores[arm] = unpack(arms[arm], "test", "number", values)
        print(name, arm, "scored", len(values), flush=True)
    if lock != frozen():
        raise ValueError("Study changed")
    out = dest / name
    put(out / "scores.json", encode(scores))
    put(out / "summary.json", encode(summary(scores)))
    put(
        out / "manifest.json",
        encode({**meta, "scores_sha256": sha(out / "scores.json")}),
    )
    print(read(out)["paired_reverse"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=MODEL_IDS)
    p.add_argument("--source", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda", "mps"), default="mps")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--out", type=Path, default=DEST)
    a = p.parse_args()
    run(a.name, a.source or fetch(a.name), a.device, a.batch, a.out)
