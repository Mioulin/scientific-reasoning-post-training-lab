"""Build a new 48-question GSM8K panel and link to all twelve natural key pairs."""

import json
import os
import random
import re
from pathlib import Path

from design import DATA, digest, get, h, sample, save


def gsm():
    path = Path(os.environ["TMP5"]) / "source/gsm8k.jsonl"
    assert digest(path) == get(DATA / "gsm_source.json")["sha256"]
    avoid = set(get(DATA / "exclude_e5.json"))
    assert len(avoid) == 64
    selected = []
    for i, line in enumerate(path.read_text().splitlines()):
        r = json.loads(line)
        q = r["question"]
        ans = r["answer"].split("#### ")[-1].strip().replace(",", "")
        if i in avoid or not re.fullmatch(r"[1-9]\d{1,2}", ans):
            continue
        if not (3 <= r["answer"].count("<<") <= 5 and 140 <= len(q) <= 375):
            continue
        if ans in re.findall(r"\d+", q.replace(",", "")):
            continue
        selected.append((i, q, int(ans)))
    rng = random.Random(85191)
    rng.shuffle(selected)
    return selected


EXCLUSIONS = {
    380: "Interest period unspecified",
    293: "Ambiguous multiplicative phrase",
    1211: "Dosage context excluded from deliberate errors",
    1003: "Four weeks and perspective unspecified",
    187: "Simple versus compound interest",
}
ROLES = ["valid", "early", "middle", "late"]


def panel():
    raw = [row for row in gsm() if row[0] not in EXCLUSIONS][:48]
    rows = []
    for i, q, k in raw:
        rows.append(
            {
                "id": f"gsm8k-{i}",
                "source": "gsm",
                "key": k,
                "role": "intervention",
                "views": [q],
                "options": [],
            }
        )
    frozen = get(DATA / "design.json")["rows"]
    for j, x in enumerate(sample()[1][:114]):
        if x["key"] != x["slot"]:
            continue
        assert {k: v for k, v in x.items() if k != "text"} == frozen[j]
        rows.append(
            {
                "id": x["id"],
                "source": x["source"],
                "key": int(x["options"][x["key"]]),
                "role": x["match"],
                "views": x["text"],
                "options": x["options"],
                "marker": x["label"],
                "paired": x["paired"],
                "index": j,
            }
        )
    assert len(rows) == 72
    rng = random.Random(8074)
    for j in range(0, 72, 4):
        positions = list(range(4))
        rng.shuffle(positions)
        roles = ROLES.copy()
        rng.shuffle(roles)
        for n, r in enumerate(rows[j : j + 4]):
            r["orders"] = {
                a: roles[(positions[n] + i) % 4] for i, a in enumerate("abcd")
            }
    for j, r in enumerate(rows):
        r["tag"] = f"T{j:02}"
        r["hashes"] = list(map(h, r["views"]))
    return rows


def freeze():
    dest = DATA / "panel.json"
    rows = [{k: v for k, v in row.items() if k != "views"} for row in panel()]
    if dest.exists():
        assert get(dest) == rows
    else:
        save(dest, rows)
    return rows


def decks(path):
    for a in "abcd":
        out = []
        for r in panel():
            out.append(
                {
                    "tag": r["tag"],
                    "role": r["orders"][a],
                    "question": r["views"][-1],
                    "digits": len(str(r["key"])) if r["source"] == "gsm" else None,
                }
            )
        random.Random(887 + ord(a)).shuffle(out)
        save(path / f"{a}_deck.json", out)


if __name__ == "__main__":
    print("Locked", len(freeze()), "items.")
