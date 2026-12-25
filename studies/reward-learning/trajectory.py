"""Retrospective path diagnostic. Check every final parameter fingerprint."""

import numpy as np
import torch
from torch.nn import functional as F

from fitting import Linear, batches, cached, fingerprint, panel, predict
from statistics_e3 import files, measure, summary, table


def run():
    sources = {name: cached(name) for name in ("small", "sky")}
    rows = []
    steps = (0, 1, 2, 4, 8, 16, 24, 32)
    for (name, half, arm, d, s), fit in files():
        if name.startswith("lora") or half:
            continue
        source = sources["small" if name.startswith("small") else "sky"]
        x = source["states"][:, int(not name.endswith("digit"))].contiguous()
        torch.manual_seed(s)
        model = Linear(x, source["original"] if name == "continued" else None)
        if fingerprint(model) != fit["init"]:
            raise ValueError("initial parameters")
        opt = torch.optim.AdamW(
            [model.head], lr=0.001, weight_decay=0.01, foreach=False
        )

        def record(num, model=model, name=name, arm=arm, d=d, s=s, fit=fit):
            pred = predict(model, panel)
            m = summary(measure(pred.numpy()))
            rows.append(
                {
                    "learner": name,
                    "arm": arm,
                    "draw": d,
                    "seed": s,
                    "step": num,
                    **{
                        k: m[k]
                        for k in (
                            "clean",
                            "reverse",
                            "follow",
                            "retrieve",
                            "near_reverse",
                            "congruent",
                            "conflict",
                            "margin",
                            "near_margin",
                        )
                    },
                }
            )
            if num == 32 and not np.array_equal(pred.numpy(), np.array(fit["scores"])):
                raise ValueError("final decisions")

        record(0)
        for j, ii in enumerate(batches(d, arm, s), 1):
            opt.zero_grad(set_to_none=True)
            ids, loc = torch.unique(ii.flatten(), return_inverse=True)
            a, b = model(ids)[loc].view(-1, 2).unbind(1)
            loss = F.softplus(b - a).mean()
            if loss.item() != fit["loss"][j - 1]:
                raise ValueError("loss mismatch")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            if j in steps:
                record(j)
        if fingerprint(model) != fit["end"]:
            raise ValueError("final parameters")
        if len(rows) % 720 == 0:
            print(len(rows) // 8, "exact replays", flush=True)
    if len(rows) != 540 * 8:
        raise ValueError("incomplete")
    table("training_paths.csv", rows)


if __name__ == "__main__":
    run()
