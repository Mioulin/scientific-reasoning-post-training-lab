"""Post-hoc numerical replay of all 12 contest key matches across formats."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

import score as engine
from design import DATA, MODELS, ROOT, digest, get, inputs, save


@torch.inference_mode()
def run(name, folder):
    torch.set_num_threads(1)
    engine.DTYPE = torch.float32
    engine.filecheck(name, folder)
    tok = engine.AutoTokenizer.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False
    )
    items = get(DATA / "design.json")["rows"]
    ix = [
        i for i, x in enumerate(items) if x["source"] != "aqua" and x["match"] == "key"
    ]
    assert len(ix) == 12
    formats = ["word", "letter", "worked"]
    keep = []
    for fmt in formats:
        pairs = inputs(fmt)
        keep.extend(p for i in ix for p in pairs[10 * i : 10 * i + 10])
    assert len(keep) == 360
    ids = engine.tokenize(tok, keep)
    print(name, len(ix), len(ids), sum(map(len, ids)), flush=True)
    queue = engine.BoundedQueue()
    # Equal-length batches and no padding. This is also an alternative to the 8B grouping.
    engine.add_batches(queue, "study", ids)
    start = time.monotonic()
    small = name == "sky_qwen"
    if small:
        net, info = engine.AutoModelForSequenceClassification.from_pretrained(
            folder,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            dtype=torch.float32,
            device_map={"": engine.DEVICE},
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
        net = engine.stream(folder, tok, queue, start)
    assert net.score.weight.dtype == torch.float32 and net.score.bias is None
    out = torch.full((len(ids),), float("nan"), dtype=torch.float64)
    w = net.score.weight.flatten().cpu().double()
    for _, j, _, x in queue:
        hid = net.model(input_ids=x, use_cache=False).last_hidden_state if small else x
        assert hid.dtype == torch.float32
        out[j] = hid[:, -1].cpu().double() @ w
    assert torch.isfinite(out).all()
    dest = ROOT / "precision"
    dest.mkdir(exist_ok=True)
    dest = dest / (name + ".npz")
    np.savez_compressed(
        dest, indices=np.array(ix), scores=out.numpy().reshape(3, 12, 2, 5)
    )
    save(
        dest.with_suffix(".json"),
        {
            "model": name,
            "formats": formats,
            "input_hashes": {f: digest(DATA / (f + "_inputs.json")) for f in formats},
            "tokens": sum(map(len, ids)),
            "design": digest(DATA / "design.json"),
            "archive": digest(dest),
            "script": digest(__file__),
            "engine": digest(ROOT / "score.py"),
            "seconds": round(time.monotonic() - start, 2),
        },
    )
    print("Saved", name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=MODELS)
    p.add_argument("source", type=Path)
    a = p.parse_args()
    run(a.model, a.source)
