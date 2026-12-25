"""Evaluate the complete frozen panel. Never choose models from test scores."""

import argparse
import json
import time

import torch

from .pair_design import CONDITIONS, ROOT, RUN, menu, save, settings, sha
from .pair_model import WEIGHTS, Prefix, RewardTail, fingerprint, train
from .pairs import encode
from .pairs_verify import verify


def panel(cfg, pre):
    result = []
    for seed in cfg["seeds"]:
        initial, order = set(), set()
        for arm in cfg["arms"]:
            key = f"{arm}_{seed}"
            state = json.loads((RUN / f"{key}.json").read_text())
            weights = WEIGHTS / f"{key}.safetensors"
            if (
                state["provenance"] != pre.provenance
                or state["adapter_sha256"] != sha(weights)
                or len(state["history"]) != 72
                or not state["reloaded"]
                or state["seed"] != seed
                or state["arm"] != arm
            ):
                raise ValueError(f"Unverified fit {key}")
            initial.add(state["init"])
            order.add(tuple(tuple(h["indices"]) for h in state["history"]))
            result.append((seed, arm, weights, state))
        if len(initial) != 1 or len(order) != 1:
            raise ValueError(f"Unmatched models for seed {seed}")
    return result


def layout(items):
    for r in items:
        if r["split"] == "train":
            continue
        for cond in CONDITIONS if r["split"] == "test" else ("compact",):
            yield r["id"], cond, menu(r, cond)


def unpack(pre, scores, items):
    for uid, cond, cases in layout(items):
        pair = [[scores[pre.index[q, v]] for v in (a, b)] for q, a, b, _ in cases]
        yield {"id": uid, "condition": cond, "scores": pair}


@torch.no_grad()
def full_check(pre, tail, strings, scores):
    # The native model with adapted layers, no right padding or activation cache.
    original = pre.model.layers
    pre.model.layers = original[: -len(tail.layers)] + tail.layers
    diffs = []
    try:
        for i in (0, 1, 2, 3, len(strings) // 2, len(strings) - 1):
            ids = torch.tensor([pre.tokens(*strings[i])], device=pre.device)
            h = pre.model(ids, use_cache=False).last_hidden_state
            val = tail.head(h[:, -1]).item()
            diffs.append(abs(scores[i] - val))
    finally:
        pre.model.layers = original
    if max(diffs) > 0.003:
        raise ValueError(f"Cached scores failed reference check {diffs}")
    return diffs


@torch.no_grad()
def evaluate(cache, device):
    cfg, items = settings()
    audit = verify(items)
    pre = Prefix(cache, cfg, device)
    fits = panel(cfg, pre)
    strings = list(
        dict.fromkeys((q, v) for _, _, cases in layout(items) for q, a, b, _ in cases for v in (a, b))
    )
    trace = {"fits": {}, "input": audit, "evaluator_sha256": sha(__file__)}
    trace["prefix"] = pre.build(strings, RewardTail(pre.model, cfg, 0, device))
    print(trace["prefix"], flush=True)
    out = ROOT / "scores"
    out.mkdir(exist_ok=True)
    for seed, arm, weights, state in fits:
        key = f"{arm}_{seed}"
        path = out / (key + ".jsonl")
        start = time.monotonic()
        tail = RewardTail(pre.model, cfg, seed, device).restore(weights)
        if fingerprint(tail.adapters()) != state["final"]:
            raise ValueError("Adaptation fingerprint mismatch")
        scores = []
        for i in range(0, len(strings), 32):
            scores.extend(tail(*pre.batch(slice(i, i + 32))).tolist())
        if not torch.isfinite(torch.tensor(scores)).all():
            raise ValueError("Nonfinite outputs")
        diff = full_check(pre, tail, strings, scores)
        output = encode(unpack(pre, scores, items))
        if path.exists() and path.read_bytes() != output:
            raise FileExistsError("Preserve original measurements. Use a clean run directory.")
        path.write_bytes(output)
        trace["fits"][key] = {
            "seconds": time.monotonic() - start,
            "checkpoint_sha256": state["adapter_sha256"],
            "score_sha256": sha(path),
            "abs_errors": diff,
            "sequences": len(scores),
        }
        print(key, "verified", len(scores), "seconds", round(time.monotonic() - start, 1), flush=True)
    save(ROOT / "evaluation.json", trace)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["train", "evaluate"])
    p.add_argument("--cache", default=".cache/huggingface")
    p.add_argument("--device", choices=["mps", "cuda", "cpu"], default="cpu")
    args = p.parse_args()
    _cfg, items = settings()
    verify(items)
    if args.stage == "train":
        train(args.cache, args.device)
    else:
        evaluate(args.cache, args.device)


if __name__ == "__main__":
    main()
