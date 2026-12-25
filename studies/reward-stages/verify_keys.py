"""Check all 72 answer keys by explicit arithmetic on quantities transcribed from problem statements."""

from check_maths import solve
from design import DATA, get


def verify():
    rows = get(DATA / "panel.json")
    calc = [
        40 - 40 // 4 - 40 // 8,
        4 / 2 + 8 + 8 / 4,
        12 - 12 // 3 + 20,
        50 - 20 - 40 / 2,
        2 / 4 * 20 + 2.25 / 3 * 8,
        100 + 5 + 30 + 2 * 100,
        41 - 4 - 4 * 6,
        22 * 5 + 4 * 8,
        43 * 3 + 23 * 4,
        80 * 3 + 7 * 8,
        (20 + 10) * 28,
        100 * 1.2 / 12,
        120 + 3 * 6,
        7 * 8 / 4,
        80 + 60 + 35,
        60 + 180 + 126,
        (43 - 7) / 4 + 7,
        (23 - 5) * (6 - 3) / (3 - 1),
        12 * 12 - 10 - 6,
        31 + 50 + 45 + 62,
        52 + 44 + 48 + 24,
        4 + 6 + 18,
        30 * 4 / 10 * 1.25,
        24 + 10 + 26 * 7 / 13,
        56 * (4 + 2),
        500 * (0.5 - 0.4) * 7,
        (15 - 2) * 60 / 10,
        4 * 2 + 1 + 5 * 3,
        20 * 8 + 3 * 30,
        24 / 4 + 8 / 2,
        3 * 2 + 4 * 3 - 2 * 2,
        56 / 4 + 12 + 24,
        1000 * 0.8 - 50 * 14,
        12 * 3 - 12 / 2,
        20 * 0.3 + 40 * 0.2,
        7 * 10 - 3 - 30,
        200 + (5 + 15 + 30) * 2 - 180,
        (26 / 2 + 56 / 8 * 12) * 3,
        52 * (4 / 2 + 1),
        6 + 6 / 2 + 4,
        4 / 2 + 3 * 3,
        (3 * 60 - 30) / 10 * 5,
        90 // (7 * 1.5 - 3) + 1,
        4 * 15 * 0.5 + 2 * 10 * 0.6,
        20 + 4 * 10,
        (56 + 46 + 26) * 0.5,
        6 * 75 + 2 * 120 + 2 * 40,
        3 * 60 - 20 - 40 - 20,
    ]
    assert len(calc) == 48
    for x, r in zip(calc, rows[:48], strict=True):
        assert abs(r["key"] - x) < 1e-8, (x, r)
    all_items = get(DATA / "design.json")["rows"]
    assert len(solve(all_items)) == 128
    for r in rows[48:]:
        x = all_items[r["index"]]
        assert x["id"] == r["id"] and int(x["options"][x["key"]]) == r["key"]
    return len(rows)


if __name__ == "__main__":
    print(verify(), "answer keys verified.")
