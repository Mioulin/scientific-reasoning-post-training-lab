"""Arithmetic recheck of all task keys. Parameters are transcribed from source questions.

This verifies final values and the option mapping. It cannot certify the prose or
the original authors' intentions. Rows use the frozen Experiment 6 order.
"""

from fractions import Fraction
from itertools import combinations_with_replacement, permutations, product
from math import comb, factorial, hypot, isqrt, lcm, prod, sqrt
from statistics import median, multimode

from design import DATA, get


def prime(n):
    return n > 1 and all(n % i for i in range(2, isqrt(n) + 1))


def digits(n):
    return list(map(int, str(n)))


def only(vals):
    x = set(vals)
    assert len(x) == 1, x
    return x.pop()


def fold():
    grid = [[[4 * i + j + 1] for j in range(4)] for i in range(4)]
    for top in [True, False]:
        size = len(grid)
        dest = range(size // 2, size) if top else range(size // 2)
        grid = [
            [grid[i][j] + grid[size - 1 - i][j][::-1] for j in range(4)] for i in dest
        ]
    grid = [[stack] for stack in grid[0]]
    for left in [False, True]:
        size = len(grid)
        dest = range(size // 2, size) if left else range(size // 2)
        grid = [[grid[i][0] + grid[size - 1 - i][0][::-1]] for i in dest]
    return grid[0][0][-1]


def coins():
    for k in range(1, 15):
        for bag in combinations_with_replacement([1, 5, 10, 25], k):
            covered = 0
            for coin in bag:
                if coin > covered + 1:
                    break
                covered += coin
            if covered >= 99:
                return k
    raise AssertionError


def solve(rows):
    out = {}

    def options(i):
        return [int(a) for a in rows[i]["options"]]

    def check(i, v):
        assert i not in out and v == int(v)
        out[i] = int(v)
        r = rows[i]
        assert options(i)[r["key"]] == v, (i, r["id"], v, options(i)[r["key"]])

    check(0, sum(8 < n * n < 80 for n in range(10)))
    table = [[1, 2, 3, 4], [2, 4, 1, 3], [3, 1, 4, 2], [4, 3, 2, 1]]

    def op(x, y):
        return table[x - 1][y - 1]

    check(1, op(op(2, 4), op(1, 3)))
    check(2, only(b for b in range(10) if (10 * b + 2) * (70 + b) == 6396))
    check(3, only(i for i in range(1, 10) if isqrt(45 - i) ** 2 == 45 - i))
    check(4, int(max("12345", key=lambda i: int("12345".replace(i, "9")))))
    check(5, 2 * 2 + comb(2, 2))
    check(6, only(set(options(6)) - {i * i % 10 for i in range(10)}))
    check(
        7,
        only(
            max(i, j)
            for i, j in product(range(12), repeat=2)
            if i + j == 11 and i * j == 24
        ),
    )
    a = [
        [10, 6, 4, 3, 2],
        [11, 7, 14, 10, 8],
        [8, 3, 4, 5, 9],
        [13, 4, 15, 12, 1],
        [8, 2, 5, 9, 3],
    ]
    check(
        8,
        only(
            x
            for row in a
            for j, x in enumerate(row)
            if min(row) == x == max(r[j] for r in a)
        ),
    )
    check(9, sum([8, 4, 2, 1]))
    check(10, fold())
    check(11, 3 * (5 - 1) + 1)
    check(12, (5 - 15 // 5) * 3)
    check(13, coins())
    check(
        14,
        next(n for n in range(200) if "".join(map(str, range(n + 1))).count("2") > 22)
        - 1,
    )
    check(
        15,
        sum(
            t[0] != 0 and t[-1] % 5 == 0 and max(t) == 5
            for t in permutations(range(6), 4)
        ),
    )
    check(16, 40 * 8)
    check(17, 5000 - sum(range(991, 1000, 2)))
    check(18, prod(range(1, 7)) % 10)
    check(19, sum(sum(digits(i)) == 26 for i in range(100, 1000, 2)))
    check(20, sum(sum(digits(i)) == 25 for i in range(100, 1000)))
    check(21, max(10 - 4 - 3, 0))
    check(22, sum(36 % (i + 2) == 0 for i in range(1, 37)))
    n = str(25**7 * 8**3)
    check(23, len(n) - len(n.rstrip("0")))
    check(24, next(i for i in range(20) if 4 ** (i + 1) == 128 * 2**i))
    check(25, len({a + b for a, b in product((1, 3, 5), (2, 4, 6))}))
    k = 98
    for _ in range(97):
        k = k * 9 if k < 10 else k // 2 if k % 2 == 0 else k - 5
    check(26, k)
    check(27, only(n for n in options(27) if 99 % n == 0))
    check(28, max(len({i // 3 for i in range(t, t + 8)}) for t in range(3)))
    check(29, (25 * 56 - 20 * 55) // 100)
    check(30, min(p for p in permutations([1, 2, 3, 4, 9]) if not p[-1] % 2)[-2])
    check(31, sum(36 % n == n % 4 == 0 for n in range(1, 37)))
    check(32, sum(5 * a + 2 * b == 17 for a, b in product(range(9), repeat=2)))
    check(33, 12 * 12 // 18)
    check(34, sum(range(2, 9, 2)) // 4)
    check(35, Fraction(16 + 8, 4 - 2))
    check(
        36, prod(digits(next(n for n in range(2003, 3000) if str(n) == str(n)[::-1])))
    )

    def perm(x):
        return len({p for p in permutations(str(x)) if p[0] != "0"})

    check(37, perm(2004))
    check(38, only(t for t in range(8) if 3 * t + 2 * (7 - t) == 19))
    check(39, 2 * (3 + 4))
    check(40, comb(4, 3))
    check(41, 240 // 10 - 210 // 15)
    check(42, sum(sum(digits(n)) == 7 for n in range(10, 100)))
    check(43, 24 * sum(Fraction(1, n) for n in (2, 3, 4)))
    check(
        44,
        min(
            a + b + c
            for a, b, c in product(range(16), repeat=3)
            if 6 * a + 12 * b + 24 * c == 90
        ),
    )
    check(45, 12 * 30 // 20)
    check(46, sum(20005 + 10 * d > 20050 for d in range(10)))
    check(47, sum([n for n in range(2, 251) if 250 % n == 0 and prime(n)][:2]))
    check(48, hypot(24 / 2, 120 / 24))
    check(49, 2 * 90 // 5)
    check(50, 60 // (12 - 8))
    check(51, 50 - 13)
    check(
        52,
        min(
            2 * n // 5 + 3 * n // 4 - n
            for n in range(1, 201)
            if not n % 5 and not n % 4
        ),
    )
    check(
        53,
        only(
            r + g + b
            for r, g, b in product(range(9), repeat=3)
            if r + g == 4 and g + b == 6 and b + r == 8
        ),
    )
    check(54, len(str(4**5 * 5**10)))
    check(
        55,
        sum(
            a + b > c and a + b + c == 23 and len({a, b, c}) == 2
            for a, b, c in combinations_with_replacement(range(1, 23), 3)
        ),
    )
    check(
        56,
        only(
            x
            for x in range(1, 60)
            if (seq := [3, 4, 5, 6, 6, 7, x])
            and multimode(seq) == [median(seq)]
            and sum(seq) == 7 * median(seq)
        ),
    )
    check(57, perm(2012))
    check(58, (-23) % 6)
    check(59, Fraction(12 * 9, 3**2))
    check(
        60,
        min(n + 3 * n // 5 + 5 * n // 8 for n in range(1, 100) if n % 5 == n % 8 == 0),
    )
    check(61, 21 + 30 - 26)
    v = [a + b + c for a, b, c in product(range(8), repeat=3) if a + 2 * b + 5 * c == 7]
    check(62, max(v) - min(v))
    n = 3000 // 450
    check(63, n + (3000 - n * 450) // 100)
    check(
        64,
        only(
            c
            for a, b, c in permutations([i for i in range(10, 32) if prime(i)], 3)
            if a + c < b + c < a + b <= 31
        ),
    )
    check(65, only(2 * g + 2 for g in range(21) if g * g + (g + 2) ** 2 == 394))
    check(66, factorial(2) * factorial(3))
    check(67, 60 // 4 - 60 // 10)
    check(68, only(n % 11 for n in range(10, 100) if n % 10 == 3 and n % 9 == 1))
    check(69, 4 * 15 // 6)
    check(70, sum(n for n in range(2, 2017) if 2016 % n == 0 and prime(n)))
    check(71, sum(digits(i) == sorted(set(digits(i))) for i in range(2021, 2400)))
    check(72, sum(i + int(str(i)[::-1]) == 132 for i in range(10, 100)))
    check(73, only(i + 2 for i in range(2, 100) if 10 * i == 3 * (3 * i + 3)))
    check(
        74,
        min(
            lcm(a, c)
            for a, b, c in product(range(1, 16), repeat=3)
            if lcm(a, b) == 12 and lcm(b, c) == 15
        ),
    )
    check(
        75,
        only(
            2 * w + 3 * x + 5 * y + 7 * z
            for w, x, y, z in product(range(10), repeat=4)
            if 2**w * 3**x * 5**y * 7**z == 588
        ),
    )
    check(
        76,
        only(
            i % 10
            for i in range(10, 100)
            if sum([prime(i), i % 2 == 0, i % 7 == 0, "9" in str(i)]) == 3
        ),
    )
    check(77, only(i for i in range(10) if (102 + 10 * i) % 11 == 0))
    check(78, only(n % 8 for n in range(20180, 20190) if not n % 9))
    cash = {2}
    for _ in range(3):
        cash = {v for k in cash for v in (k * 2, k + 3)}
    check(79, len(cash))
    check(80, 75 // 5)
    check(81, round(100 * (41 - 7) / 41, -1))
    check(
        82,
        only(n for n in range(16) if factorial(5) * factorial(9) == 12 * factorial(n)),
    )
    check(83, only(n for n in range(100) if (18 + n) * 5 == (36 + n) * 3))
    check(
        84,
        sum(
            a * b * c == 100 and a < b < c
            for a in range(1, 5)
            for b in range(1, 11)
            for c in range(1, 101)
        ),
    )
    check(85, (222222 - 22222 - 2222 - 222 - 22 - 2) % 10)
    check(86, 30 - 2 * (6 + 5) - 5)
    check(87, min(5 * k - 6 for k in range(1, 20) if 5 * k >= 6))
    check(88, only(n for n in range(1, 15) if n + 4 * n == 30))
    check(89, only(n for n in range(15, 20) if not (sum(range(15, 20)) - n) % 4))
    check(
        90,
        only(
            set(options(90))
            - {a + b for a, b in product(range(1, 7), repeat=2) if (a * b) % 6 == 0}
        ),
    )
    check(91, 3 * 2 * 2)
    check(
        92,
        only(
            n
            for n in range(-50, 200)
            if sum(v := [2, 6, 7, 7, 28, n]) == 12 * median(v)
        ),
    )
    check(
        93,
        sum(digits(next(n for n in range(99999, 9999, -1) if prod(digits(n)) == 120))),
    )
    check(94, len(range(10, 100, 10)))
    check(95, sum("4" in str(i) for i in range(10, 100)))
    check(96, round(35 / 4))
    check(97, sum(20 % i == 0 for i in range(1, 21)))
    check(
        98,
        only(sum(digits(n)) for n in range(100000) if 3 * (100000 + n) == 10 * n + 1),
    )
    check(99, sum(prod(digits(n)) == 36 for n in range(100, 1000)))
    check(100, 11410 * 4 // 3260)
    check(101, only(n for n in range(31) if sum([2, 9, 4, n, 2 * n]) == 30))
    check(102, only(n for n in range(31) if 4 * n + 2 * (30 - n) == 100))
    check(
        103, sum(digits(next(n for n in range(13932, 15000) if str(n) == str(n)[::-1])))
    )
    check(
        104,
        only(n for n in options(104) if sum(k for k in range(1, n) if not n % k) > n),
    )
    check(105, 3 * 63 // 7)
    check(106, 70 // 5)
    check(107, len(set(permutations("479"))))
    check(108, only(n for n in options(108) if 5 * n % 6 == 0))
    check(109, (11 - 1) // 2 + 3)
    check(110, min(options(110), key=lambda x: abs(x - 10)))
    check(111, 24 // 2)
    check(112, 5**2)
    check(113, only(n for n in options(113) if n < 5))
    for i, a, b in [(114, 6, 8), (121, 8, 6), (122, 8, 14), (123, 8, 16)]:
        check(i, round(hypot(a, b) / 2))
    for i in [115, 116, 118, 120, 127]:
        check(
            i,
            only(
                set(options(i)) - {sum(range(1, n + 1, 2)) % 10 for n in range(2, 101)}
            ),
        )
    check(117, sqrt(15**2 - 9**2))
    check(119, sqrt(10**2 - 6**2))
    check(124, 10 * 4)
    check(125, hypot(16, 12))
    check(126, hypot(8, 6))
    assert len(out) == len(rows) == 128
    return out


if __name__ == "__main__":
    print(
        "Independently calculated",
        len(solve(get(DATA / "design.json")["rows"])),
        "keys from transcribed quantities and rules.",
    )
