"""Score four record ID variants with all nine fixed reward models."""

import argparse

import torch

from .data import response
from .pair_design import ROOT, save, settings, sha
from .pair_eval import full_check, panel
from .pair_model import Prefix, RewardTail, fingerprint
from .pairs import encode
from .tag_items import TAG_FILE, generate_tags, prompts


def unpack(rows, pre, scores):
    for row in rows:

        def pair(q, row=row):
            return [scores[pre.index[q, response(v)]] for v in row["values"]]

        yield {"id": row["id"], "scores": [[pair(q) for q in view] for view in prompts(row)]}


@torch.no_grad()
def run(cache, device):
    cfg, _ = settings()
    rows = list(generate_tags())
    if TAG_FILE.read_bytes() != encode(rows):
        raise ValueError("Unexpected intervention data")
    pre = Prefix(cache, cfg, device)
    fits = panel(cfg, pre)
    strings = list(
        dict.fromkeys(
            (q, response(v)) for r in rows for view in prompts(r) for q in view for v in r["values"]
        )
    )
    trace = {
        "fits": {},
        "input_sha256": sha(TAG_FILE),
        "source_sha256": sha(__file__),
        "prefix": pre.build(strings, RewardTail(pre.model, cfg, 0, device)),
    }
    print(trace["prefix"], flush=True)
    out = ROOT / "tags"
    out.mkdir(exist_ok=True)
    for seed, arm, weights, state in fits:
        key = f"{arm}_{seed}"
        path = out / (key + ".jsonl")
        tail = RewardTail(pre.model, cfg, seed, device).restore(weights)
        if fingerprint(tail.adapters()) != state["final"]:
            raise ValueError("Changed adaptation")
        scores = []
        for i in range(0, len(strings), 32):
            scores.extend(tail(*pre.batch(slice(i, i + 32))).tolist())
        if not torch.isfinite(torch.tensor(scores)).all():
            raise ValueError("Nonfinite score")
        errors = full_check(pre, tail, strings, scores)
        payload = encode(unpack(rows, pre, scores))
        if path.exists() and path.read_bytes() != payload:
            raise FileExistsError(path)
        path.write_bytes(payload)
        trace["fits"][key] = {
            "checkpoint_sha256": state["adapter_sha256"],
            "score_sha256": sha(path),
            "abs_errors": errors,
            "sequences": len(scores),
        }
        print(key, "verified", len(scores), flush=True)
    save(out / "manifest.json", trace)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default=".cache/huggingface")
    parser.add_argument("--device", choices=["mps", "cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    run(args.cache, args.device)
