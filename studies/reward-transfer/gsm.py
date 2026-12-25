"""Deterministic sample frame for the free-response questions."""

import hashlib
import json
import re


def h(s):
    return hashlib.sha256(s.encode()).hexdigest()


def sample(path):
    data = [
        json.loads(line) for line in (path / "gsm8k.jsonl").read_text().splitlines()
    ]
    frames = []
    for digits in [2, 3]:
        elig = []
        for i, d in enumerate(data):
            a = d["answer"].split("#### ")[-1].strip()
            if (
                not re.fullmatch(r"[1-9][0-9]*", a)
                or len(a) != digits
                or len(d["question"]) > 480
            ):
                continue
            elig.append((i, d["question"], a, d["answer"]))
        order = sorted(elig, key=lambda row: h("gsm5/" + str(row[0])))
        frames.extend(order[:40])
    return frames
