"""Audit tokenisation of every question and option in all twelve main panels."""

import argparse
import hashlib
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

from design import DATA, FORMATS, MODELS, ROOT, get, inputs, save


def check(model, path):
    tok = AutoTokenizer.from_pretrained(
        path, local_files_only=True, trust_remote_code=False
    )
    d = get(DATA / "design.json")
    reports = {}
    for fmt in FORMATS:
        pairs = inputs(fmt)
        batch = [
            tok.apply_chat_template(
                [{"role": "user", "content": q}, {"role": "assistant", "content": a}],
                tokenize=True,
                return_dict=False,
                add_generation_prompt=False,
            )
            for q, a in pairs
        ]
        assert len(set(map(tuple, batch))) == len(batch) == 1280
        assert max(map(len, batch)) <= 512 and all(
            tok.pad_token_id not in seq for seq in batch
        )
        counts = [
            len(tok.encode(pairs[r * 10 + i][1], add_special_tokens=False))
            for r in range(len(d["rows"]))
            for i in range(5)
        ]
        menus = [counts[i : i + 5] for i in range(0, len(counts), 5)]
        assert all(
            pairs[10 * i + j][1] == pairs[10 * i + j + 5][1]
            for i in range(128)
            for j in range(5)
        )
        import json

        token_hash = hashlib.sha256(
            (
                json.dumps(batch, indent=2, sort_keys=True, allow_nan=False) + "\n"
            ).encode()
        ).hexdigest()
        reports[fmt] = {
            "token_hash": token_hash,
            "tokens": sum(map(len, batch)),
            "response_counts": menus,
            "histogram": {str(k): v for k, v in Counter(counts).items()},
            "max_input": max(map(len, batch)),
            "equal_menu_lengths": sum(len(set(v)) == 1 for v in menus),
        }
        print(
            model,
            fmt,
            len(counts),
            min(counts),
            max(counts),
            round(sum(counts) / len(counts), 2),
            reports[fmt]["equal_menu_lengths"],
        )
        s = (
            ROOT
            / "results"
            / (model + ("" if fmt == "number" else "_" + fmt) + ".json")
        )
        if s.exists():
            assert token_hash == get(s)["token_sha256"]
    dest = DATA / (model + "_tokens.json")
    if dest.exists():
        assert get(dest) == reports
    else:
        save(dest, reports)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("locations", type=Path, nargs=3)
    opt = p.parse_args()
    for m, l in zip(MODELS, opt.locations, strict=True):
        check(m, l)
