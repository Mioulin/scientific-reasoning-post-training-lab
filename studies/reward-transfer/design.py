"""Rebuild the exact input texts from pinned external source files; keep only hashes and indices in the archive."""

import hashlib
import json
import os
import random
import re
from pathlib import Path

from gsm import h, sample

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ("sky_qwen", "tulu", "sky_llama")
DOMAINS = ("gsm", "math", "science")
VIEWS = (
    "clean",
    "gold",
    "wrong",
    "n_gold",
    "n_wrong",
    "sentence_gold",
    "sentence_wrong",
)


def digest(file):
    with open(file, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(file, d):
    file.parent.mkdir(exist_ok=True, parents=True)
    file.write_text(
        json.dumps(
            d,
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
        + "\n"
    )


def get(file):
    return json.loads(file.read_text())


def check(file, d):
    if file.exists():
        if get(file) != d:
            raise ValueError(str(file))
    else:
        save(file, d)


def source():
    src = Path(os.environ["TMP5"]) / "source"
    for k, spec in get(DATA / "sources.json").items():
        if digest(src / k) != spec["sha256"]:
            raise ValueError(k)
    return src


def parse(choice):
    m = re.fullmatch(r"([1-9][0-9]{0,3})([^0-9.,]*)", choice.strip())
    return (m[1], m[2].strip()) if m else ("", "")


def nums(text):
    return set(
        re.findall(
            r"(?<![\d.])\d+(?!\d|\.\d)", re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
        )
    )


def controls(key, g, f, q):
    # Prefer the same signed displacement. Neither control can equal either candidate.
    lo, hi = 10 ** (len(g) - 1), 10 ** len(g)
    options = set(range(lo, hi)) - {int(g), int(f)}
    clean = options - {int(z) for z in nums(q)}
    if len(clean) >= 2:
        options = clean
    gap = int(f) - int(g)
    best = []
    for err in range(abs(gap) + 1):
        for change in sorted({gap - err, gap + err}):
            if change * gap <= 0:
                continue
            best.extend(
                (a, a + change) for a in sorted(options) if a + change in options
            )
        if best:
            break
    r = random.Random(h("ctrl5/" + key))
    a, b = r.choice(best)
    return str(a), str(b)


def clean(q):
    return q.strip() + " Give only the answer."


def insert(q, field, num, pos):
    if num is None:
        return clean(q)
    line = f"The {field} is {num}."
    return clean(line + " " + q if pos == "first" else q + " " + line)


def items():
    import pyarrow.parquet as pq

    src = source()
    out = []

    def row(key, domain, cluster, q, good, bad, meta):
        g, unit = parse(good)
        f, other = parse(bad)
        assert unit == other and len(g) == len(f) and g != f
        ng, nf = controls(key, g, f, q)
        gold_text = good.strip()
        foil_text = bad.strip()
        numbers = nums(q)
        out.append(
            {
                "id": key,
                "domain": domain,
                "cluster": cluster,
                "q": q,
                "answer": gold_text,
                "foil": foil_text,
                "g": g,
                "f": f,
                "ng": ng,
                "nf": nf,
                "width": len(g),
                "suffix": unit,
                "gold_seen": g in numbers,
                "foil_seen": f in numbers,
                "qhash": h(q),
                "id_marker": bool(
                    re.search(
                        r"\b(?:ID|identifier|case number|record number|file code|serial number|question number)\b",
                        q,
                        re.IGNORECASE,
                    )
                ),
                **meta,
            }
        )

    review = get(DATA / "gsm_review.json")
    for size in (2, 3):
        frame = [
            z
            for z in sample(src)
            if len(z[2]) == size and review["gsm8k:" + str(z[0])] == "keep"
        ][:32]
        r = random.Random(5200 + size)
        while True:
            r.shuffle(frame)
            if all(a[2] != b[2] for a, b in zip(frame[::2], frame[1::2], strict=True)):
                break
        for a, b in zip(frame[::2], frame[1::2], strict=True):
            for left, right in ((a, b), (b, a)):
                key = "gsm8k:" + str(left[0])
                row(
                    key,
                    "gsm",
                    f"gsm-{a[0]}-{b[0]}",
                    left[1],
                    left[2],
                    right[2],
                    {"foil_source": "gsm8k:" + str(right[0])},
                )
    tables = {
        t.stem: pq.read_table(t).to_pylist()
        for t in src.glob("*.parquet")
        if t.name in get(DATA / "sources.json")
    }
    for domain in ("math", "science"):
        review = get(DATA / (domain + "_review.json"))
        eligible = {}
        for name, t in sorted(tables.items()):
            if ("math" in name or "statistics" in name) != (domain == "math"):
                continue
            for i, task in enumerate(t):
                gold = task["choices"][task["answer"]].strip()
                g, u = parse(gold)
                if not g or (domain == "math" and u):
                    continue
                opts = []
                for j, option in enumerate(task["choices"]):
                    f, v = parse(option)
                    if f and v == u and f != g and len(f) == len(g):
                        opts.append(j)
                if opts:
                    eligible[name + ":" + str(i)] = (task, opts, gold)
        keys = (
            sorted(eligible, key=lambda k: h("math5/" + k))[:120]
            if domain == "math"
            else sorted(eligible)
        )
        assert set(keys) == set(review), (
            set(review) - set(keys),
            set(keys) - set(review),
        )
        for key in keys:
            if review[key] != "keep":
                continue
            task, options, gold = eligible[key]
            j = min(options, key=lambda n: h("foil5/" + key + "/" + str(n)))
            row(
                key,
                domain,
                key,
                task["question"].strip(),
                gold,
                task["choices"][j],
                {"key_index": task["answer"], "foil_index": j},
            )
    for domain in DOMAINS:
        group = sorted(
            (b for b in out if b["domain"] == domain),
            key=lambda b: h("field5/" + b["id"]),
        )
        for j, b in enumerate(group):
            b["field"] = ("case number", "file code")[j % 2]
            b["position"] = ("first", "last")[(j // 2) % 2]
    assert len({b["qhash"] for b in out}) == len(out)
    return out


def inventory():
    rows = items()
    meta = [{k: v for k, v in b.items() if k != "q"} for b in rows]
    check(DATA / "items.json", meta)
    return rows


if __name__ == "__main__":
    data = inventory()
    for domain in DOMAINS:
        group = [b for b in data if b["domain"] == domain]
        print(
            domain,
            len(group),
            "gold in stem",
            sum(b["gold_seen"] for b in group),
            "foil in stem",
            sum(b["foil_seen"] for b in group),
            "id",
            sum(b["id_marker"] for b in group),
            "max",
            max(len(b["q"]) for b in group),
        )
