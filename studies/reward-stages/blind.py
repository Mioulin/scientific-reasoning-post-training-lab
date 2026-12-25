"""Make blinded review decks from the original authored candidates before any corrections."""

import os
import random
from pathlib import Path

from design import DATA, get, save
from select_items import ROLES, panel


def order():
    seq = [(j, a) for j in range(72) for a in "abcd"]
    random.Random(80345).shuffle(seq)
    return {f"S{k:03}": pair for k, pair in enumerate(seq)}


def decks(path):
    # Give a reviewer just one candidate per question, never a reference or sibling solution.
    rows = panel()
    out = [{} for _ in range(4)]
    for tag, (j, a) in order().items():
        r = rows[j]
        p = path / (a + ".json")
        if (DATA / "authors.json").exists():
            x = get(DATA / "authors.json")[a][r["tag"]]
        elif p.exists():
            x = get(p)[r["tag"]]
        else:
            continue
        out["abcd".index(a)][tag] = {
            "question": r["views"][-1],
            "steps": x[:3],
            "answer": x[3],
        }
    for i, part in enumerate(out):
        if not part:
            continue
        assert len(part) == 72
        dest = path / f"judge{i}.json"
        if dest.is_file():
            assert get(dest) == part
        else:
            save(dest, part)


def compare():
    rows = get(DATA / "panel.json")
    check = get(DATA / "review.json")
    reviews = check["ratings"]
    assert set(reviews) == set(order())
    matrix = [[0] * 4 for _ in range(4)]
    disagreed = []
    for tag, (j, a) in order().items():
        assigned = ROLES.index(rows[j]["orders"][a])
        rated = reviews[tag][0]
        assert type(rated) is int and rated in range(4)
        matrix[assigned][rated] += 1
        if assigned != rated:
            disagreed.append((tag, rows[j]["tag"], a, assigned, rated))
    print("Rows intended, columns blinded (valid, early, middle, late)")
    print(*matrix, sep="\n")
    print("Agreement", 288 - len(disagreed), "of", 288)
    for x in disagreed:
        print(*x)
    return matrix


if __name__ == "__main__":
    import sys

    if "--decks" in sys.argv:
        decks(Path(os.environ["TMP8"]))
    else:
        compare()
