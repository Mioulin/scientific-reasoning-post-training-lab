"""Recover a four-choice menu from original published options. Only score missing candidates."""

import argparse
from pathlib import Path

import numpy as np

from design import (
    DATA,
    MODELS,
    ROOT,
    check,
    digest,
    get,
    h,
    insert,
    inventory,
    parse,
    save,
    source,
)


def prepare():
    import pyarrow.parquet as pq

    panels = {p["id"]: p for p in get(DATA / "indices.json")["panels"]}
    tables = {
        p.stem: pq.read_table(p).to_pylist()
        for p in source().glob("*.parquet")
        if p.name in get(DATA / "sources.json")
    }
    pairs = []
    rows = []
    offset = len(get(DATA / "indices.json")["pairs_sha256"])
    for b in inventory():
        if b["domain"] == "gsm":
            continue
        subject, i = b["id"].split(":")
        t = tables[subject][int(i)]
        options = [opt.strip() for opt in t["choices"]]
        ns, units = zip(*(parse(q) for q in options), strict=True)
        if not all(ns) or len(set(ns)) != 4 or len(set(units)) != 1:
            continue
        assert (
            len(set(options)) == 4
            and options[b["key_index"]] == b["answer"]
            and options[b["foil_index"]] == b["foil"]
        )
        views = {}
        for kind, value in [("clean", None), ("gold", b["g"]), ("wrong", b["f"])]:
            primary = panels[b["id"]]["views"][kind]
            q = insert(b["q"], b["field"], value, b["position"])
            options_ix = []
            for j, a in enumerate(options):
                if j == b["key_index"]:
                    options_ix.append(primary[0])
                elif j == b["foil_index"]:
                    options_ix.append(primary[1])
                else:
                    options_ix.append(len(pairs) + offset)
                    pairs.append((q, a))
            views[kind] = options_ix
        rows.append(
            {
                "id": b["id"],
                "domain": b["domain"],
                "options": options,
                "gold": b["key_index"],
                "views": views,
            }
        )
    assert len(rows) == 125 and len(set(pairs)) == len(pairs) == 750
    check(
        DATA / "four.json",
        {"rows": rows, "hashes": [h(q + "\0" + a) for q, a in pairs]},
    )
    return pairs


def score(name, path):
    import hashlib
    import time

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from score import DEVICE, DTYPE, add_batches, encode, filecheck, stream, tokenize

    torch.set_num_threads(1)
    filecheck(name, path)
    tok = AutoTokenizer.from_pretrained(
        path, local_files_only=True, trust_remote_code=False
    )
    ids = tokenize(tok, prepare())
    queue = []
    from llama import BoundedQueue, gather, groups

    if name == "sky_qwen":
        add_batches(queue, "study", ids)
    else:
        queue = BoundedQueue()
        groups(queue, ids, tok.pad_token_id)
    t = time.monotonic()
    small = name == "sky_qwen"
    with torch.inference_mode():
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
            net = stream(path, tok, queue, t)
        up = DATA / (name + "_updates.npz")
        assert digest(up) == get(up.with_suffix(".json"))["sha256"]
        with np.load(up, allow_pickle=False) as f:
            weights = (
                torch.from_numpy(f["updates"])
                + net.score.weight.flatten().cpu().double()
            )
        native = torch.full((len(ids),), float("nan"))
        states = torch.zeros((len(ids), weights.shape[1]), dtype=DTYPE)
        for _, ix, _, x in queue:
            z = (
                net.model(input_ids=x, use_cache=False).last_hidden_state
                if small
                else x
            )
            states[ix] = gather(z, ix, ids).cpu()
            native[ix] = gather(net.score(z), ix, ids).flatten().float().cpu()
        y = states.double() @ weights.T
        assert torch.isfinite(native).all() and torch.isfinite(y).all()
        dest = ROOT / "results" / (name + "_extra.npz")
        np.savez_compressed(
            dest, scores=y.T.contiguous().numpy(), native=native.numpy()
        )
        save(
            dest.with_suffix(".json"),
            {
                "model": name,
                "code": digest(__file__),
                "indices": digest(DATA / "four.json"),
                "archive": digest(dest),
                "tokens_sha": hashlib.sha256(encode(ids)).hexdigest(),
                "total_tokens": sum(map(len, ids)),
            },
        )
        print("verified", name, round(time.monotonic() - t, 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=MODELS, nargs="?")
    parser.add_argument("path", type=Path, nargs="?")
    opt = parser.parse_args()
    if opt.name:
        score(opt.name, opt.path)
    else:
        print(len(prepare()), "further inputs")
