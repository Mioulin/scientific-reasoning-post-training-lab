"""Paired Bradley–Terry training with fixed schedules and a shared evaluation panel."""

import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from design import ARMS, DRAWS, ROOT, SEEDS, VIEWS, digest, encoded, idx, inputs, save

CACHE = Path(os.environ["TMP3"])
OUT = ROOT / "results"
torch.set_num_threads(1)
data = inputs()
entries, ev, tr = idx(data)
panel = torch.tensor(
    [[ev[r["uid"]][view] for view in VIEWS] for r in data["evaluation"]]
)
assert torch.equal(panel.flatten(), torch.arange(1536))
# The first 48 blocks are test, the last 16 are development.
DEV = panel[48:, 0]


def check():
    for p, sha in json.loads((ROOT / "data/design_lock.json").read_text()).items():
        if digest(ROOT / p) != sha:
            raise ValueError("Design drift " + p)
    if encoded(data) != (ROOT / "data/items.json").read_bytes():
        raise ValueError("Regeneration differs")


def cached(name):
    check()
    meta = json.loads((CACHE / (name + "_meta.json")).read_text())
    f = CACHE / (name + ".pt")
    if (
        hashlib.sha256(encoded(entries)).hexdigest() != meta["index"]
        or digest(f) != meta["features_sha"]
    ):
        raise ValueError("Stale inputs")
    save(OUT / "features" / (name + ".json"), meta)
    return torch.load(f, map_location="cpu", weights_only=True)


def batches(draw, arm, seed, half=False):
    groups = tr[str(draw)][arm][: (2 if half else 4)]
    r = random.Random(seed)
    spec = [b for g in groups for b in g[:5]]
    common = [b for g in groups for b in g[5:]]
    steps = []
    for epoch in range(16 if half else 8):
        r.shuffle(spec)
        r.shuffle(common)
        for i in range(len(groups)):
            chosen = spec[5 * i : 5 * i + 5] + common[15 * i : 15 * i + 15]
            steps.append(torch.tensor([p for b in chosen for p in b]))
    if len(steps) != 32:
        raise ValueError("Wrong number of updates")
    return steps


class Linear(nn.Module):
    def __init__(self, x, weights=None):
        super().__init__()
        self.x = x
        self.head = nn.Parameter(
            torch.empty(x.shape[1]).normal_(0, 0.002)
            if weights is None
            else weights.clone()
        )

    def forward(self, ix):
        return self.x[ix] @ self.head


def fingerprint(model):
    h = hashlib.sha256()
    for k, v in model.named_parameters():
        if v.requires_grad:
            h.update(k.encode() + v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def predict(model, ix):
    with torch.no_grad():
        return torch.cat(
            [model(t).detach().cpu() for t in ix.flatten().split(96)]
        ).view(ix.shape)


def optimise(model, steps, probe, dev=True):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": [p], "lr": 0.001 if p is model.head else 0.0003} for p in params],
        weight_decay=0.01,
        foreach=False,
    )
    history = []
    losses = []

    def record(step):
        s = predict(model, probe)
        d = s[:, 0] - s[:, 1]
        h = {
            "step": step,
            "train_n": len(s),
            "train_correct": int((d > 0).sum()),
            "train_loss": float(F.softplus(-d).mean()),
        }
        if dev:
            val = predict(model, DEV)
            good = torch.stack(
                (val[:, 0, 0] > val[:, 0, 1], val[:, 1, 1] > val[:, 1, 0]), 1
            )
            h.update(dev_correct=int(good.sum()), dev_both=int(good.all(1).sum()))
        history.append(h)

    record(0)
    for step, ii in enumerate(steps, 1):
        opt.zero_grad(set_to_none=True)
        # Duplicates have the same value and contribute their original multiplicity.
        unique, inverse = torch.unique(ii.flatten(), return_inverse=True)
        pred = model(unique)
        a, b = pred[inverse.to(pred.device)].view(-1, 2).unbind(1)
        loss = F.softplus(b - a).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        losses.append(loss.detach())
        if step in (4, 16, 32):
            record(step)
    return history, torch.stack(losses).cpu().tolist()


def mini(build):
    # Eight mirrored arithmetic blocks, 16 preferences. Check memorisation only.
    ii = torch.tensor(
        [b[i] for b in tr[str(DRAWS[0])]["plain"][0][5:13] for i in (0, 2)]
    )
    torch.manual_seed(SEEDS[0])
    model = build()
    history, _ = optimise(model, [ii] * 32, ii, False)
    return history


def fit(build, name, draw, seed, arm, half):
    key = f"{name}_{draw}_{seed}_{arm}" + ("_half" if half else "")
    f = OUT / "fits" / (key + ".json")
    if f.exists():
        raise FileExistsError(f)
    torch.manual_seed(seed)
    model = build()
    init = fingerprint(model)
    steps = batches(draw, arm, seed, half)
    n = 2 if half else 4
    probe = torch.cat(steps[:n])
    history, losses = optimise(model, steps, probe)
    scores = predict(model, panel)
    if not scores.isfinite().all():
        raise ValueError("Nonfinite scores")
    end = fingerprint(model)
    if end == init:
        raise ValueError("No change")
    params = {
        k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad
    }
    folder = CACHE / "models"
    folder.mkdir(exist_ok=True)
    torch.save(params, folder / (key + ".pt"))
    save(
        f,
        {
            "learner": name,
            "arm": arm,
            "draw": draw,
            "seed": seed,
            "half": half,
            "init": init,
            "end": end,
            "parameters": sum(v.numel() for v in params.values()),
            "history": history,
            "loss": losses,
            "scores": scores.tolist(),
        },
    )


def suite(build, name, half_allowed):
    start = time.monotonic()
    small = mini(build)
    print("tiny", name, small[-1], flush=True)
    save(OUT / "tiny" / (name + ".json"), small)
    for draw in DRAWS:
        for seed in SEEDS:
            for arm in ARMS:
                fit(build, name, draw, seed, arm, False)
                if half_allowed and arm in ("operand", "swap", "shift"):
                    fit(build, name, draw, seed, arm, True)
            print(name, draw, seed, round(time.monotonic() - start, 2), flush=True)


def main(name):
    h = cached(name)
    save(OUT / "reference" / (name + ".json"), h["reference"][panel].tolist())
    for i, pos in enumerate(("end", "digit")):
        x = h["states"][:, 1 - i].contiguous()
        suite(lambda x=x: Linear(x), name + "_" + pos, True)
    if name == "sky":
        last = h["states"][:, 1].contiguous()
        suite(lambda: Linear(last, h["original"]), "continued", False)


if __name__ == "__main__":
    main(sys.argv[1])
