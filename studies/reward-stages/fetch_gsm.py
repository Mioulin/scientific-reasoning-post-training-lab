"""Fetch only the pinned GSM8K test file when missing, then check its bytes."""

import hashlib
import os
import urllib.request
from pathlib import Path

from design import DATA, digest, get


def fetch():
    source = get(DATA / "gsm_source.json")
    path = Path(os.environ["TMP5"]) / "source/gsm8k.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with urllib.request.urlopen(source["url"], timeout=90) as f:
            b = f.read()
        if hashlib.sha256(b).hexdigest() != source["sha256"]:
            raise ValueError("Source has changed")
        path.write_bytes(b)
    assert path.stat().st_size == source["size"] and digest(path) == source["sha256"]
    print("Verified", path.name)


if __name__ == "__main__":
    fetch()
