"""Optional local check of fitted weights against fingerprints and stored decisions."""

import hashlib

import torch

from fitting import CACHE, cached, panel
from statistics_e3 import files


def check():
    source = {k: cached(k)["states"] for k in ("small", "sky")}
    err = []
    n = 0
    for key, run in files():
        learner, half, arm, d, s = key
        folder = CACHE / "models"
        file = folder / (f"{learner}_{d}_{s}_{arm}" + ("_half" if half else "") + ".pt")
        stored = torch.load(file, map_location="cpu", weights_only=True)
        h = hashlib.sha256()
        for name, t in stored.items():
            h.update(name.encode() + t.contiguous().numpy().tobytes())
        if run["end"] != h.hexdigest():
            raise ValueError(file.name)
        n += 1
        if learner.startswith("lora"):
            continue
        x = source["small" if learner.startswith("small") else "sky"][
            :, int(not learner.endswith("digit"))
        ]
        scores = torch.cat(
            [x[ix] @ stored["head"] for ix in panel.flatten().split(96)]
        ).view(panel.shape)
        err.append((scores - torch.tensor(run["scores"])).abs().max().item())
    if n != 864 or len(err) != 648 or max(err) > 1e-5:
        raise ValueError("Fit replay failure")
    print(
        "All",
        n,
        "fingerprints matched. Recomputed",
        len(err),
        "linear panels. Maximum absolute difference",
        max(err),
    )


if __name__ == "__main__":
    check()
