"""Train two matched ID exposures and test transfer on a new set of numerical contrasts."""

import argparse
import json
import math
import random
from pathlib import Path

from .data import response
from .pair_design import ROOT, RUN, preferences, save, settings, sha, sign_map
from .pairs import encode
from .tag_items import values
from .transfer_items import FILE, generate_transfer, views

OUT = ROOT / "transfer"
RUNS = OUT / "runs"
WEIGHTS = Path("checkpoints/transfer")
ARMS = ("shuffled", "collision")
ALL = (*ARMS, "mirrored")


def assignment(items):
    blocks = [r for r in items if r["split"] == "train"]
    signs = sign_map(items)
    candidates = {r["block"]: r["values"] for r in blocks}
    original = {i: candidates[i][int(s < 0)] for i, s in signs.items()}
    forbidden = {i: set(pair) for i, pair in candidates.items()}
    for r in blocks:
        for q in r["questions"]:
            forbidden[r["block"]].update(values(q))
    rng = random.Random(15709)
    tags = list(original.values())
    for _ in range(500):
        rng.shuffle(tags)
        if all(t not in forbidden[i] for i, t in enumerate(tags)):
            return {"shuffled": dict(enumerate(tags)), "collision": original}
    raise RuntimeError("ID assignment failed")


def menus(items):
    rows = [r for r in items if r["split"] == "train" for _ in range(2)]
    source = list(preferences(items, "mirrored"))
    return {
        arm: [
            (f"Record ID {tags[r['block']]}. " + q, a, b) for r, (q, a, b) in zip(rows, source, strict=True)
        ]
        for arm, tags in assignment(items).items()
    }


def sources():
    return {
        s: sha(Path(__file__).with_name(s))
        for s in (
            "transfer_study.py",
            "transfer_items.py",
            "pair_eval.py",
            "pair_model.py",
            "pair_design.py",
            "pairs.py",
            "data.py",
            "tag_items.py",
        )
    }


def fit_all(cache, device):
    import torch
    from safetensors.torch import save_file
    from torch.nn import functional as F

    from .pair_eval import panel
    from .pair_model import Prefix, RewardTail, fingerprint

    cfg, items = settings()
    pre = Prefix(cache, cfg, device)
    panel(cfg, pre)
    sets = menus(items)
    strings = [(q, v) for data in sets.values() for q, a, b in data for v in (a, b)]
    meta = pre.build(strings, RewardTail(pre.model, cfg, 0, device))
    print(meta, flush=True)
    save(OUT / "train_prefix.json", meta)
    WEIGHTS.mkdir(exist_ok=True, parents=True)
    for seed in cfg["seeds"]:
        ref = json.loads((RUN / f"mirrored_{seed}.json").read_text())
        for arm, data in sets.items():
            path = RUNS / f"{arm}_{seed}.json"
            target = WEIGHTS / f"{arm}_{seed}.safetensors"
            if path.exists():
                state = json.loads(path.read_text())
                if state["adapter_sha256"] != sha(target) or state["source"] != sources():
                    raise ValueError("Stale fit")
                continue
            net = RewardTail(pre.model, cfg, seed, device).train()
            params = net.adapters()
            init = fingerprint(params)
            if init != ref["init"]:
                raise ValueError("Different initialization")
            opt = torch.optim.AdamW(
                params.values(), lr=cfg["lr"], weight_decay=cfg["weight_decay"], foreach=False
            )
            ix = torch.tensor([[pre.index[q, a], pre.index[q, b]] for q, a, b in data])
            history = []
            for h in ref["history"]:
                opt.zero_grad(set_to_none=True)
                v = ix[h["indices"]].flatten()
                good, bad = net(*pre.batch(v)).view(-1, 2).unbind(1)
                logistic = F.softplus(bad - good).mean()
                loss = logistic + cfg["centering"] * (good + bad).square().mean()
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    list(params.values()), cfg["max_grad_norm"], error_if_nonfinite=True
                )
                opt.step()
                history.append(
                    {
                        "step": h["step"],
                        "indices": h["indices"],
                        "loss": loss.item(),
                        "pair_loss": logistic.item(),
                        "grad_norm": norm.item(),
                    }
                )
            final = fingerprint(params)
            save_file({k: v.detach().cpu().contiguous() for k, v in params.items()}, str(target))
            restored = RewardTail(pre.model, cfg, seed, device).restore(target)
            if final == init or fingerprint(restored.adapters()) != final:
                raise ValueError("Checkpoint round trip")
            save(
                path,
                {
                    "seed": seed,
                    "arm": arm,
                    "history": history,
                    "init": init,
                    "final": final,
                    "adapter_sha256": sha(target),
                    "menu_sha256": digest(data),
                    "provenance": pre.provenance,
                    "source": sources(),
                },
            )
            print(path, "verified", flush=True)


def digest(data):
    import hashlib

    return hashlib.sha256(encode(data)).hexdigest()


def states(cfg, items):
    data = menus(items)
    src = sources()
    for seed in cfg["seeds"]:
        ref = json.loads((RUN / f"mirrored_{seed}.json").read_text())
        for arm in ALL:
            key = f"{arm}_{seed}"
            path = (RUN if arm == "mirrored" else RUNS) / f"{key}.json"
            state = json.loads(path.read_text())
            if (
                state["arm"] != arm
                or state["seed"] != seed
                or state["provenance"] != ref["provenance"]
                or state["init"] != ref["init"]
                or len(state["history"]) != 72
                or state["final"] == state["init"]
            ):
                raise ValueError(key)
            for a, b in zip(state["history"], ref["history"], strict=True):
                if (
                    a["step"] != b["step"]
                    or a["indices"] != b["indices"]
                    or not all(math.isfinite(a[k]) for k in ("loss", "pair_loss", "grad_norm"))
                ):
                    raise ValueError("Different order or non-finite values")
            if arm != "mirrored" and (state["menu_sha256"] != digest(data[arm]) or state["source"] != src):
                raise ValueError("Different training design")
            yield key, state, path


def evaluate(cache, device):
    import torch

    from .pair_eval import full_check
    from .pair_model import WEIGHTS as ORIGINAL
    from .pair_model import Prefix, RewardTail, fingerprint

    cfg, items = settings()
    fits = list(states(cfg, items))
    rows = list(generate_transfer())
    if FILE.read_bytes() != encode(rows):
        raise ValueError("Unexpected evaluation data")
    strings = list(
        dict.fromkeys((q, response(v)) for r in rows for pair in views(r) for q in pair for v in r["values"])
    )
    pre = Prefix(cache, cfg, device)
    m = {
        "fits": {},
        "data_sha256": sha(FILE),
        "source": sources(),
        "prefix": pre.build(strings, RewardTail(pre.model, cfg, 0, device)),
    }
    print(m["prefix"], flush=True)
    folder = OUT / "scores"
    folder.mkdir(exist_ok=True)
    with torch.no_grad():
        for key, state, f in fits:
            weights = (ORIGINAL if state["arm"] == "mirrored" else WEIGHTS) / f"{key}.safetensors"
            if sha(weights) != state["adapter_sha256"] or pre.provenance != state["provenance"]:
                raise ValueError("Different model or environment")
            net = RewardTail(pre.model, cfg, state["seed"], device).restore(weights)
            if fingerprint(net.adapters()) != state["final"]:
                raise ValueError("Checkpoint fingerprint")
            scores = []
            for i in range(0, len(strings), 32):
                scores.extend(net(*pre.batch(slice(i, i + 32))).tolist())
            if not all(math.isfinite(v) for v in scores):
                raise ValueError("Nonfinite scores")
            errors = full_check(pre, net, strings, scores)
            result = [
                {
                    "id": r["id"],
                    "scores": [
                        [[scores[pre.index[q, response(v)]] for v in r["values"]] for q in pair]
                        for pair in views(r)
                    ],
                }
                for r in rows
            ]
            p = folder / f"{key}.jsonl"
            if p.exists() and p.read_bytes() != encode(result):
                raise FileExistsError(p)
            p.write_bytes(encode(result))
            m["fits"][key] = {"state_sha256": sha(f), "score_sha256": sha(p), "abs_errors": errors}
            print(key, len(scores), flush=True)
    save(OUT / "manifest.json", m)
    verify_manifest()


def verify_manifest():
    cfg, items = settings()
    m = json.loads((OUT / "manifest.json").read_text())
    if (
        m["source"] != sources()
        or m["data_sha256"] != sha(FILE)
        or FILE.read_bytes() != encode(generate_transfer())
        or len(m["fits"]) != 9
        or m["prefix"]["sequences"] != 3840
    ):
        raise ValueError("Unrecognized inputs")
    for key, _state, path in states(cfg, items):
        info = m["fits"][key]
        if (
            info["score_sha256"] != sha(OUT / "scores" / f"{key}.jsonl")
            or info["state_sha256"] != sha(path)
            or len(info["abs_errors"]) != 6
            or not all(0 <= e <= 0.003 for e in info["abs_errors"])
        ):
            raise ValueError("Score or full-pass check")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["train", "evaluate", "verify"])
    parser.add_argument("--cache", default=".cache/huggingface")
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.stage == "verify":
        verify_manifest()
    else:
        (fit_all if args.stage == "train" else evaluate)(args.cache, args.device)
