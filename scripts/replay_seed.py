"""Rebuild one mirrored fit in isolation. Run from an installed, archived checkout."""

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

from scireason import pairs
from scireason.pair_design import preferences, save, settings
from scireason.pair_model import Prefix, RewardTail, fit
from scireason.pairs_verify import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache/huggingface"))
    parser.add_argument("--device", choices=["mps", "cuda", "cpu"], default="mps")
    args = parser.parse_args()
    cache = args.cache.resolve(strict=True)
    root = Path.cwd()
    out = Path(tempfile.mkdtemp(dir=root, prefix="rerun."))
    print(out)
    shutil.copytree("configs", out / "configs")
    os.chdir(out)
    pairs.save()
    cfg, rows = settings()
    verify(rows)
    pre = Prefix(cache, cfg, args.device)
    strings = [(q, a) for arm in cfg["arms"] for q, g, b in preferences(rows, arm) for a in (g, b)]
    print(pre.build(strings, RewardTail(pre.model, cfg, 0, args.device)))
    fit(pre, rows, "mirrored", 17, cfg)
    p = Path("experiments/pairs/runs/mirrored_17.json")
    new = json.loads(p.read_text())
    ref = json.loads((root / p).read_text())
    check = {
        "same": {k: new[k] == ref[k] for k in ref if k != "seconds"},
        "reference": ref["final"],
        "replay": new["final"],
        "file_sha256": new["adapter_sha256"],
    }
    print(check)
    save(out / "replay.json", check)


if __name__ == "__main__":
    main()
