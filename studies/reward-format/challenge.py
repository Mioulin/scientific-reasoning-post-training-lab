"""Score a correct mathematical argument against an alternative containing an earlier error."""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import torch

import score as engine
from design import DATA, MODELS, ROOT, digest, get, h, inputs, save, spell


def prepare():
    design = get(DATA / "design.json")
    rows = design["rows"]
    wrong = get(DATA / "mistakes.json")
    target = {r["id"] for r in rows if r["source"] != "aqua" and r["slot"] == r["key"]}
    assert set(wrong) == target and len(target) == 24
    full = inputs("worked")
    sols = get(DATA / "solutions.json")
    plan = []
    pairs = []
    for i, r in enumerate(rows):
        if r["id"] not in target:
            continue
        alternative = wrong[r["id"]]
        j, k = r["key"], alternative["option"]
        assert j != k
        plan.append(
            {
                "i": i,
                "key": j,
                "wrong": k,
                "id": r["id"],
                "label_match": r["match"] == "key",
            }
        )
        for typ in ["digit", "word"]:
            for state in range(2):
                for slot, tmp in [(j, sols[r["id"]]), (k, alternative["reasoning"])]:
                    assert tmp.endswith("{answer}.") and tmp.count("{answer}") == 1
                    q, a = full[10 * i + 5 * state + slot]
                    v = r["options"][slot]
                    response = tmp.replace(
                        "{answer}", v if typ == "digit" else spell(int(v))
                    )
                    if typ == "digit" and slot == j:
                        assert response == a
                    pairs.append((q, response))
    hashes = [h(q + "\0" + a) for q, a in pairs]
    assert len(set(hashes)) == len(hashes) == 192
    return pairs, {"items": plan, "hashes": hashes}


@torch.inference_mode()
def score(model, folder, only_test):
    torch.set_num_threads(1)
    pairs, manifest = prepare()
    assert get(DATA / "challenge.json") == manifest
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
    d = ROOT / "challenge"
    d.mkdir(exist_ok=True)
    path = d / (model + ".npz")
    np.savez_compressed(
        path,
        scores=high.numpy().reshape(24, 2, 2, 2),
        native=native.numpy().reshape(24, 2, 2, 2),
    )
    save(
        path.with_suffix(".json"),
        {
            "archive": digest(path),
            "engine": digest(ROOT / "score.py"),
            "script": digest(__file__),
            "design": digest(DATA / "challenge.json"),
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
        _, spec = prepare()
        dest = DATA / "challenge.json"
        if dest.exists():
            assert get(dest) == spec
        else:
            save(dest, spec)
        print(len(spec["items"]), len(spec["hashes"]))
    else:
        score(args.model, args.folder, args.test)
