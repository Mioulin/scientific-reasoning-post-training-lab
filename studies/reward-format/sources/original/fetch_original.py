"""Verify or obtain the 12 files listed in the Experiment 5 manifest."""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    directory.mkdir(exist_ok=True, parents=True)
    specs = json.loads((HERE / "sources.json").read_text())
    for name, spec in specs.items():
        path = directory / name
        if path.exists():
            payload = path.read_bytes()
        else:
            with urllib.request.urlopen(spec["url"], timeout=90) as r:
                payload = r.read()
        if hashlib.sha256(payload).hexdigest() != spec["sha256"]:
            raise ValueError(f"Unexpected content for {name}")
        if not path.exists():
            path.write_bytes(payload)
        print(f"Verified {name}")


if __name__ == "__main__":
    main()
