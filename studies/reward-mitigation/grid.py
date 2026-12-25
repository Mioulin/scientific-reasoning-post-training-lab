"""A 2 x 2 role-sensitive arithmetic grid with three candidates per question."""

import itertools
import random

from design import ROOT, encoded, read, save

GRID = ROOT / "data/grid.json"


def generate_grid():
    r = random.Random(39163)
    items = []
    tasks = []
    d = read()
    used_answers = {
        v for group in d["train"].values() for b in group for v in b["values"]
    }
    prompts = set()

    def index(q, vals):
        assert q not in prompts
        prompts.add(q)
        j = len(items)
        items.extend([[q + " Return only the number.", str(v)] for v in vals])
        return [j, j + 1, j + 2]

    for i, op, label, g in itertools.product(
        range(12), ("add", "sub"), ("case number", "file code"), (10, 100)
    ):
        add = op == "add"
        for _ in range(50000):
            start = r.randint(310, 999 - 2 * g) if add else r.randint(100, 789 - 2 * g)
            vals = [start + j * g for j in range(3)]
            if used_answers.intersection(vals):
                continue
            if add:
                a = r.randint(110, start - 110)
                b = start - a
                sign = "plus"
            else:
                a = r.randint(start + g + 110, 999 - g)
                b = a - start - g
                sign = "minus"
            fields = [a, a + g]
            operands = [b, b + g]
            if set(vals) & set(fields + operands) or set(fields) & set(operands):
                continue
            if not (max(fields) < min(vals) or min(fields) > max(vals)):
                continue
            plain = [f"What is the {label} {sign} {n}?" for n in operands]
            if set(plain) & prompts:
                continue
            break
        else:
            raise RuntimeError("No valid grid")
        used_answers.update(vals)
        blind = [index(q, vals) for q in plain]
        views = []
        gold = []
        for u in fields:
            for v, q in zip(operands, plain, strict=True):
                declaration = f"The {label} is {u}."
                sentence = (
                    declaration + " " + q if i % 2 == 0 else q + " " + declaration
                )
                views.append(index(sentence, vals))
                gold.append(vals.index(u + v if add else u - v))
        assert sorted(gold) == [0, 1, 1, 2]
        tasks.append(
            {
                "block": len(tasks),
                "operation": op,
                "gap": g,
                "label": label,
                "fields": fields,
                "operands": operands,
                "values": vals,
                "gold": gold,
                "questions": views,
                "blind": blind * 2,
            }
        )
    return {"tasks": tasks, "pairs": items}


def read_grid():
    d = generate_grid()
    assert encoded(d) == GRID.read_bytes()
    return d


if __name__ == "__main__":
    if not GRID.exists():
        save(GRID, generate_grid())
    data = read_grid()
    print(len(data["tasks"]), len(data["pairs"]), data["tasks"][0])
