"""Check the study inputs and analysis code against the local pre-run manifest."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOCK = ROOT / "data/lock.json"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def expected():
    names = [
        "protocol.md",
        "generate.py",
        "verify_items.py",
        "render.py",
        "metrics.py",
        "data/items.jsonl",
    ]
    return {k: sha(ROOT / k) for k in names}


def check():
    if expected() != json.loads(LOCK.read_text()):
        raise ValueError("Study definition has changed")
    return sha(LOCK)


if __name__ == "__main__":
    if not LOCK.exists():
        LOCK.write_text(json.dumps(expected(), indent=2, sort_keys=True) + "\n")
    print(check())
