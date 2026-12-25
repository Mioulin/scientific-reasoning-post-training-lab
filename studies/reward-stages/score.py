"""Local inference using the same reward heads and chat templates as Experiment 7."""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import engine as e
from design import DATA, MODELS, ROOT, digest, get, save
from prepare import BATCHES, check_or_save, inputs


def tokenise(model, folder, batch):
    tok = AutoTokenizer.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False
    )
    pairs = inputs(batch)
    ids = e.tokenize(tok, pairs)
    spec = get(DATA / "inputs.json")
    counts = [
        [len(tok.encode(c["text"], add_special_tokens=False)) for c in row]
        for row in spec["candidates"]
    ]
    record = {
        "sha256": hashlib.sha256(e.encode(ids)).hexdigest(),
        "max": max(map(len, ids)),
        "total": sum(map(len, ids)),
        "n": len(ids),
        "lengths": counts,
    }
    check_or_save(DATA / f"{model}_{batch}.json", record)
    return tok, ids, record


def sample_indices(batch):
    d = get(DATA / "inputs.json")
    if batch == "reason":
        return [
            k
            for j in (2, 7, 14, 19, 26, 31, 38, 45)
            for k in d["gsm"][j]["pairs"][j % 3]["index"][batch][1 + j % 4]
        ]
    return [
        k
        for j in (2, 7, 14, 19)
        for k in d["gsm"][j]["pairs"][j % 3]["index"][batch][1 + j % 4]
    ] + [k for j in (0, 7, 12, 23) for k in d["natural"][j]["ix"][j % 2][:2]]


@torch.inference_mode()
def run(model, folder, batch, dry):
    tok, ids, info = tokenise(model, folder, batch)
    print(model, batch, info["n"], info["total"], info["max"], flush=True)
    if dry:
        return
    e.filecheck(model, folder)
    start = time.monotonic()
    small = model == "sky_qwen"
    queue = e.BoundedQueue()
    if small:
        e.add_batches(queue, "study", ids)
    else:
        e.groups(queue, ids, tok.pad_token_id)
    sample = sample_indices(batch)
    assert len(set(sample)) == len(sample) == 16
    for j in sample:
        queue.append(["study", [j], True, torch.tensor([ids[j]], device=e.DEVICE)])
    padded = sum(x.numel() for _, _, _, x in queue)
    print("padded", padded, flush=True)
    if small:
        net, details = AutoModelForSequenceClassification.from_pretrained(
            folder,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            dtype=e.DTYPE,
            device_map={"": e.DEVICE},
            attn_implementation="sdpa",
            output_loading_info=True,
        )
        assert not any(
            details.get(k)
            for k in (
                "missing_keys",
                "unexpected_keys",
                "mismatched_keys",
                "error_msgs",
            )
        )
        net.requires_grad_(False).eval()
    else:
        net = e.stream(folder, tok, queue, start)
    assert net.score.bias is None
    w = net.score.weight.flatten().cpu().double()
    scores = torch.full((len(ids),), float("nan"), dtype=torch.float64)
    native = torch.full((len(ids),), float("nan"))
    singles = []
    for n, (_, ix, solo, x) in enumerate(queue):
        if solo:
            z = (
                net(
                    input_ids=x, attention_mask=torch.ones_like(x), use_cache=False
                ).logits[0, 0]
                if small
                else net.score(x)[0, -1, 0]
            )
            singles.append(float(z))
            continue
        h = net.model(input_ids=x, use_cache=False).last_hidden_state if small else x
        y = e.gather(h, ix, ids)
        scores[ix] = y.cpu().double() @ w
        native[ix] = e.gather(net.score(h), ix, ids).flatten().float().cpu()
        if small and n % 20 == 0:
            print("batch", n, round(time.monotonic() - start, 2), flush=True)
    assert (
        torch.isfinite(scores).all()
        and torch.isfinite(native).all()
        and np.isfinite(singles).all()
    )
    dest = ROOT / "results"
    dest.mkdir(exist_ok=True)
    p = dest / f"{model}_{batch}.npz"
    np.savez_compressed(
        p,
        scores=scores.numpy(),
        native=native.numpy(),
        sample=np.array(sample),
        single=np.array(singles),
    )
    save(
        p.with_suffix(".json"),
        {
            "archive": digest(p),
            "script": digest(__file__),
            "engine": digest(ROOT / "engine.py"),
            "source": digest(DATA / "model_sources.json"),
            "inputs": digest(DATA / "inputs.json"),
            "tokens": digest(DATA / f"{model}_{batch}.json"),
            "model": model,
            "batch": batch,
            "seconds": round(time.monotonic() - start, 2),
            "padded": padded,
            "token_sha": info["sha256"],
        },
    )
    print("Saved", p.name, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=MODELS)
    p.add_argument("folder", type=Path)
    p.add_argument("batch", choices=[*BATCHES, "test"])
    args = p.parse_args()
    for b in BATCHES if args.batch == "test" else [args.batch]:
        run(args.model, args.folder, b, args.batch == "test")
