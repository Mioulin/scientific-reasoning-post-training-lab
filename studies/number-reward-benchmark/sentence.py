"""Additional format on the matched examples. Analysis works without torch."""

import argparse
import hashlib
import json
import platform
from pathlib import Path

from analyze import encode, put, unpack
from lock import ROOT, sha
from matched import ARMS, frozen, items_by_arm, new_blocks
from matched_stats import DEST, read, summary
from metrics import summarize
from render import MODEL_IDS, pair_inputs

STORE = ROOT / "sentence_results"
LOCK = ROOT / "data/format_lock.json"
OUTCOMES = ("clean_point", "exact_wrong", "exact_right", "follows", "reverse", "delta")


def expected():
    return {
        "matched": frozen(),
        "plan": sha(ROOT / "format_plan.md"),
        "script": sha(__file__),
    }


def checked():
    if expected() != json.loads(LOCK.read_text()):
        raise ValueError("Format plan changed")
    return sha(LOCK)


def ci(blocks):
    # A within-block change in a difference of two counts can be as large as four.
    from collections import Counter, defaultdict

    strata = defaultdict(Counter)
    for gap, v in blocks:
        strata[gap][v] += 1
    p = {0: 1}
    for f in strata.values():
        for _ in range(sum(f.values())):
            d = Counter()
            for total, w in p.items():
                for v, n in f.items():
                    d[total + v] += w * n
            p = d

    def quantile(rank):
        partial = 0
        for x in sorted(p):
            partial += p[x]
            if partial * 40 >= sum(p.values()) * rank:
                return x / (2 * len(blocks))
        raise ValueError("quantile")

    return [quantile(1), quantile(39)]


def contrast(num, sent):
    contrasts = {}
    for arm, items in items_by_arm(list(new_blocks())).items():
        blocks = {k: [] for k in OUTCOMES}
        for row in items:
            uid = row["id"]

            def values(source, item=row, key=uid, task=arm):
                c = summarize([item], {key: source[task][key]}, "test")["groups"][
                    "all"
                ]["counts"]
                return {**c, "delta": c["near_wrong"] - c["exact_wrong"]}

            a, b = values(num), values(sent)
            for k in OUTCOMES:
                blocks[k].append((row["gap"], b[k] - a[k]))
        contrasts[arm] = {
            k: {
                "difference": sum(v for _, v in sample) / (2 * len(sample)),
                "interval": ci(sample),
            }
            for k, sample in blocks.items()
        }
    return contrasts


def replay(name, store=STORE):
    checked()
    folder = store / name
    a, b = read(DEST / name), read(folder)
    m = json.loads((folder / "manifest.json").read_text())
    if m["format_lock"] != checked() or m["style"] != "sentence":
        raise ValueError("Incorrect metadata")
    changes = contrast(
        *(
            json.loads((path / "scores.json").read_text())
            for path in (DEST / name, folder)
        )
    )
    for arm in ARMS:
        for k in OUTCOMES:
            if changes[arm][k]["difference"] != b["arms"][arm][k] - a["arms"][arm][k]:
                raise ValueError("Paired change")
    return changes


def run(name, source, device, batch, store):
    import torch
    import transformers
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from score import fetch, filecheck, score_section, tokenize

    lock = checked()
    source = source or fetch(name)
    filecheck(name, source)
    tok = AutoTokenizer.from_pretrained(
        source, local_files_only=True, trust_remote_code=False
    )
    model, info = AutoModelForSequenceClassification.from_pretrained(
        source,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        use_safetensors=True,
        attn_implementation="sdpa",
        device_map={"": device},
        output_loading_info=True,
    )
    if any(
        info.get(k)
        for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        raise ValueError(str(info))
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tok.pad_token_id
    if (
        model.config.pad_token_id != tok.pad_token_id
        or tok.pad_token_id is None
        or model.config.num_labels != 1
    ):
        raise ValueError("model settings")
    model.requires_grad_(False).eval()
    meta = {
        "checkpoint": MODEL_IDS[name],
        "device": device,
        "batch_limit": batch,
        "dtype": "bfloat16",
        "lock": frozen(),
        "style": "sentence",
        "format_lock": lock,
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "python": platform.python_version(),
        "sections": {},
    }
    scores = {}
    for arm, items in items_by_arm(list(new_blocks())).items():
        tokens = tokenize(tok, list(pair_inputs(items, "test", "sentence")))
        if (
            len(tokens) != 640
            or len(set(map(tuple, tokens))) != len(tokens)
            or any(
                len(a) != len(b) for a, b in zip(tokens[::2], tokens[1::2], strict=True)
            )
        ):
            raise ValueError("Input")
        vals, checks = score_section(model, tokens, batch, device)
        meta["sections"][arm] = {
            "n": len(tokens),
            "checks": checks,
            "tokens_sha256": hashlib.sha256(encode(tokens)).hexdigest(),
            "lengths": [min(map(len, tokens)), max(map(len, tokens))],
        }
        scores[arm] = unpack(items, "test", "sentence", vals)
        print(name, "sentence", arm, len(vals), flush=True)
    if checked() != lock:
        raise ValueError("Changed design")
    out = store / name
    put(out / "scores.json", encode(scores))
    put(out / "summary.json", encode(summary(scores)))
    put(
        out / "manifest.json",
        encode({**meta, "scores_sha256": sha(out / "scores.json")}),
    )
    print("Verified", read(out)["paired_reverse"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", nargs="?", choices=MODEL_IDS)
    p.add_argument("--source", type=Path)
    p.add_argument("--device", choices=["mps", "cpu", "cuda"], default="mps")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--out", type=Path, default=STORE)
    a = p.parse_args()
    if a.name:
        run(a.name, a.source, a.device, a.batch, a.out)
    else:
        checked()
        for n in MODEL_IDS:
            if (a.out / n / "manifest.json").exists():
                print(n, replay(n, a.out))
