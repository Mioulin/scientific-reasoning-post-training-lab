"""Exploratory cyclic permutation of published options on the fixed 24-item subset."""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import torch

import score as engine
from design import DATA, MODELS, ROOT, digest, get, h, inputs, save


def make():
    pairs = inputs("letter")
    rows = get(DATA / "design.json")["rows"]
    out = []
    items = []
    for rec in get(DATA / "challenge.json")["items"]:
        i = rec["i"]
        r = rows[i]
        q = pairs[10 * i][0]
        stem, *lines = q.rsplit("\n", 5)
        labels = [
            (v if r["source"] == "amc8" else "(" + v + ")") + " " for v in r["letters"]
        ]
        vals = [v.removeprefix(t) for t, v in zip(labels, lines, strict=True)]
        assert len(set(vals)) == 5
        idx = np.arange(5)
        menus = []
        for k in range(5):
            order = np.roll(idx, -k).tolist()
            qq = (
                stem
                + "\n"
                + "\n".join(t + vals[j] for t, j in zip(labels, order, strict=True))
            )
            menus.append(order)
            if k == 0:
                assert qq == q
            else:
                for c in r["letters"]:
                    out.append((qq, c))
        assert all(sorted(z) == idx.tolist() for z in zip(*menus, strict=True))
        items.append({"i": i, "id": r["id"], "orders": menus})
    hashes = [h(q + "\0" + v) for q, v in out]
    assert len(set(hashes)) == len(hashes) == 480
    return out, {"items": items, "hashes": hashes}


@torch.inference_mode()
def score(model, folder, only_test):
    torch.set_num_threads(1)
    pairs, manifest = make()
    assert get(DATA / "rotation.json") == manifest
    tok = engine.AutoTokenizer.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False
    )
    tokens = engine.tokenize(tok, pairs)
    print(model, len(tokens), sum(map(len, tokens)), max(map(len, tokens)), flush=True)
    if only_test:
        return
    engine.filecheck(model, folder)
    start = time.monotonic()
    small = model == "sky_qwen"
    queue = engine.BoundedQueue()
    if small:
        engine.add_batches(queue, "study", tokens)
    else:
        engine.groups(queue, tokens, tok.pad_token_id)
    if small:
        net, info = engine.AutoModelForSequenceClassification.from_pretrained(
            folder,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            dtype=engine.DTYPE,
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
    assert net.score.bias is None
    native = torch.full((len(tokens),), float("nan"))
    high = native.double()
    w = net.score.weight.flatten().cpu().double()
    for _, ix, _, x in queue:
        y = net.model(input_ids=x, use_cache=False).last_hidden_state if small else x
        y = engine.gather(y, ix, tokens)
        native[ix] = net.score(y).flatten().float().cpu()
        high[ix] = y.cpu().double() @ w
    assert torch.isfinite(high).all() and torch.isfinite(native).all()
    d = ROOT / "rotation"
    d.mkdir(exist_ok=True)
    path = d / (model + ".npz")
    np.savez_compressed(
        path,
        scores=high.numpy().reshape(24, 4, 5),
        native=native.numpy().reshape(24, 4, 5),
    )
    save(
        path.with_suffix(".json"),
        {
            "archive": digest(path),
            "engine": digest(ROOT / "score.py"),
            "script": digest(__file__),
            "design": digest(DATA / "rotation.json"),
            "tokens": sum(map(len, tokens)),
            "model": model,
            "token_sha256": hashlib.sha256(engine.encode(tokens)).hexdigest(),
            "seconds": round(time.monotonic() - start, 2),
        },
    )
    print("done", model, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=MODELS + ["prepare"])
    p.add_argument("folder", type=Path, nargs="?")
    p.add_argument("--test", action="store_true")
    args = p.parse_args()
    if args.model == "prepare":
        _, spec = make()
        dest = DATA / "rotation.json"
        if dest.exists():
            assert get(dest) == spec
        else:
            save(dest, spec)
        print(len(spec["items"]), len(spec["hashes"]))
    else:
        score(args.model, args.folder, args.test)
