"""Apply frozen heads once to the three-way diagnostic. No training in this file."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from design import MODELS, ROOT, digest, save
from extract import DEVICE, DTYPE, add_batches, encode, filecheck, stream, tokenize
from grid import GRID, read_grid

RESULTS = ROOT / "results"


@torch.inference_mode()
def run(name, source):
    torch.set_num_threads(1)
    filecheck(name, source)
    file = RESULTS / (name + "_fits.npz")
    assert (
        digest(file)
        == json.loads((RESULTS / (name + "_fits.json")).read_text())["archive"]
    )
    with np.load(file, allow_pickle=False) as a:
        update = torch.from_numpy(a["updates"])
    tok = AutoTokenizer.from_pretrained(
        source, local_files_only=True, trust_remote_code=False
    )
    items = read_grid()["pairs"]
    tokens = tokenize(tok, items)
    for j in range(0, len(tokens), 3):
        assert len(set(map(len, tokens[j : j + 3]))) == 1
    queue = []
    add_batches(queue, "study", tokens)
    queue = [b for b in queue if not b[2]]
    start = time.monotonic()
    print(name, len(queue), "batches", flush=True)
    small = name == "sky_qwen"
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
    assert net.score.bias is None
    weights = update + net.score.weight.detach().flatten().cpu().double()
    hidden = torch.zeros((len(tokens), weights.shape[1]), dtype=DTYPE)
    native = torch.full((len(tokens),), float("nan"))
    for _, idx, _, x in queue:
        h = net.model(input_ids=x, use_cache=False).last_hidden_state if small else x
        hidden[idx] = h[:, -1].cpu()
        native[idx] = net.score(h)[:, -1, 0].float().cpu()
    scores = hidden.double() @ weights.T
    assert torch.isfinite(scores).all() and torch.isfinite(native).all()
    path = RESULTS / (name + "_grid.npz")
    np.savez_compressed(
        path, scores=scores.T.contiguous().numpy(), native=native.numpy()
    )
    save(
        RESULTS / (name + "_grid.json"),
        {
            "model": name,
            "data": digest(GRID),
            "heads": digest(file),
            "output": digest(path),
            "code": digest(__file__),
            "token_hash": hashlib.sha256(encode(tokens)).hexdigest(),
            "token_range": [min(map(len, tokens)), max(map(len, tokens))],
        },
    )
    print("verified", name, "in", round(time.monotonic() - start, 1), "s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=MODELS)
    p.add_argument("source", type=Path)
    a = p.parse_args()
    run(a.name, a.source)
