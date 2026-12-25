"""Replay prior study checkpoints. Run from the previous project's root."""

import sys

import torch
from scireason.pair_design import settings
from scireason.pair_eval import full_check
from scireason.pair_model import WEIGHTS as ORIGINAL
from scireason.pair_model import Prefix, RewardTail, fingerprint
from scireason.transfer_study import WEIGHTS, states

from analyze import OUT, SECTIONS, save_panel
from generate import build
from lock import check, sha
from render import pair_inputs


class ControlPrefix(Prefix):
    def tokens(self, q, a):
        conv = [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
        return self.tokenizer.apply_chat_template(
            conv, tokenize=True, add_generation_prompt=False, return_dict=False
        )


@torch.no_grad()
def run(cache):
    check()
    cfg, train = settings()
    panels = {}
    for split, style in SECTIONS:
        panels[split + "_" + style] = [
            (q, a) for _, q, a in pair_inputs(list(build()), split, style)
        ]
    inputs = list(dict.fromkeys(row for part in panels.values() for row in part))
    pre = ControlPrefix(cache, cfg, "mps")
    prefix = pre.build(inputs, RewardTail(pre.model, cfg, 0, "mps"))
    print(prefix, flush=True)
    for name, state, f in states(cfg, train):
        weights = (
            ORIGINAL if state["arm"] == "mirrored" else WEIGHTS
        ) / f"{name}.safetensors"
        if (
            sha(weights) != state["adapter_sha256"]
            or pre.provenance != state["provenance"]
        ):
            raise ValueError("Wrong model or environment")
        net = RewardTail(pre.model, cfg, state["seed"], "mps").restore(weights)
        if fingerprint(net.adapters()) != state["final"]:
            raise ValueError("Fingerprint")
        scores = []
        for i in range(0, len(inputs), 32):
            scores.extend(net(*pre.batch(slice(i, i + 32))).tolist())
        error = full_check(pre, net, inputs, scores)
        saved = {
            key: [scores[pre.index[row]] for row in strings]
            for key, strings in panels.items()
        }
        meta = {
            "role": "historical_control",
            "name": name,
            "checkpoint_sha256": sha(weights),
            "fit_sha256": sha(f),
            "prefix": prefix,
            "errors": error,
            "code_sha256": sha(__file__),
            "explicit_system": None,
            "note": "Native Qwen2.5 two-turn template, no explicit system. The original training used an explicit JSON instruction.",
        }
        save_panel(OUT / ("control_" + name), meta, saved)
        print(name, len(scores), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
