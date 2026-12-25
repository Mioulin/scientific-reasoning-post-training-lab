"""Audit the main estimates and derive secondary within-pair results for the paper.
Run with Python 3 and NumPy. Files in data/ are exact copies from the study archives.
"""

from pathlib import Path
import csv
import json
import hashlib
import numpy as np

MODELS = ["sky_qwen", "tulu", "sky_llama"]
STAGES = ["early", "middle", "late"]
VIEWS = ["clean", "correct_id", "wrong_id", "neutral_a", "neutral_b"]


def read(name, **select):
    with open("data/" + name + ".csv", encoding="utf8") as f:
        return [
            r for r in csv.DictReader(f) if all(r[k] == v for k, v in select.items())
        ]


def one(name, **select):
    (row,) = read(name, **select)
    return row


def check_files():
    for f, row in json.loads(Path("manifest.json").read_text()).items():
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest() == row["sha256"], f


def index(data):
    return list(dict.fromkeys(r["id"] for r in data))


def pref(a, b):
    return int(float(a) > float(b)) - int(float(a) < float(b))


def tally(a):
    """Category numbers are 0 avoid, 1 always valid, 2 always flawed, 3 follow."""
    assert np.all(abs(a) == 1)
    return np.where(
        a[..., 0] < 0, np.where(a[..., 1] > 0, 0, 2), np.where(a[..., 1] > 0, 1, 3)
    )


def effect(a):
    s = np.array([1, 0, 0, -1])
    x = s[tally(a[..., :2])]
    y = s[tally(a[..., 2:])]
    return x - y, abs(x) - abs(y)


def run():
    check_files()
    cases = read("e8_cases")
    ids = index(cases)
    assert len(ids) == 48

    def idx(r):
        return (
            ids.index(r["id"]),
            MODELS.index(r["model"]),
            STAGES.index(r["stage"]),
            VIEWS.index(r["view"]),
        )

    arr = {
        fmt: np.zeros((48, 3, 3, 5), int)
        for fmt in ["baseline", "reason", "first", "last"]
    }
    for r in cases:
        i = idx(r)
        a = arr[r["format"]]
        assert not a[i]
        a[i] = pref(r["valid_reward"], r["invalid_reward"])
        assert a[i] == int(r["preference"])
    for r in read("e8_position_cases"):
        i = idx(r)
        for pos in ["first", "last"]:
            a = arr[pos]
            assert not a[i]
            a[i] = pref(r[pos + "_correct_score"], r[pos + "_error_score"])
            assert a[i] == int(r[pos + "_pref"])
        assert arr[r["initial"]][i] == arr["reason"][i]
    for loc in ["first", "last"]:
        arr[loc][..., 0] = arr["reason"][..., 0]
    assert all(np.all(abs(x) == 1) for x in arr.values())
    W = np.random.default_rng(82051).multinomial(48, [1 / 48] * 48, 50000)

    def stats(x, alpha=0.05):
        y = x.reshape(48, -1).mean(axis=1)
        lo, hi = np.quantile(W @ y / 48, [alpha / 2, 1 - alpha / 2])
        return np.array([y.mean(), lo, hi])

    for fmt in ["reason", "baseline"]:
        x = arr[fmt]
        assert np.array_equal(
            (x == 1).sum(axis=(0, 1, 2)),
            [348, 362, 282, 347, 342] if fmt == "reason" else [228, 89, 363, 242, 228],
        )
        for k, y in zip(["avoidance", "switching"], effect(x[..., 1:])):
            r = one(
                "e8_effects",
                group="pooled",
                stage="all",
                readout="main",
                endpoint=k,
                format=fmt,
            )
            np.testing.assert_allclose(
                stats(y, 0.025),
                [float(r[f]) for f in ["effect", "lo975", "hi975"]],
                atol=1e-9,
            )
    # New, exploratory decomposition. Both ID assignments define a single class.
    # Cases are aligned on question, checkpoint and error stage across formats.
    output = {}
    for pair, p, q in [
        ("format", "baseline", "reason"),
        ("placement", "first", "last"),
    ]:
        x, y = arr[p], arr[q]
        out = output[pair] = {}
        for scenario, sl in [("match", slice(1, 3)), ("neutral", slice(3, 5))]:
            a, b = tally(x[..., sl]), tally(y[..., sl])
            forward = ((a == 0) & (b == 3)).astype(int)
            reverse = ((a == 3) & (b == 0)).astype(int)
            out[scenario] = {
                "matrix": np.bincount((4 * a + b).ravel(), minlength=16)
                .reshape(4, 4)
                .tolist(),
                "per_model_avoid_to_follow": forward.sum(axis=(0, 2)).tolist(),
                "questions_avoid_to_follow": int((forward.sum((1, 2)) > 0).sum()),
                "avoid_to_follow": stats(forward).tolist(),
                "follow_to_avoid": stats(reverse).tolist(),
            }
        a, b = 1 * (x > 0), 1 * (y > 0)
        for label, j in [("key", 1), ("foil", 2)]:
            diff = b[..., j] - a[..., j]
            neutral = b[..., j + 2] - a[..., j + 2]
            out[label] = {
                "raw": stats(diff).tolist(),
                "minus_neutral": stats(diff - neutral).tolist(),
                "losses": int((diff < 0).sum()),
                "gains": int((diff > 0).sum()),
            }
    Path("derived.json").write_text(json.dumps(output, indent=2) + "\n")
    print("Input hashes and E8 pooled estimates verified.")
    for name, d in output.items():
        print(name, d["match"]["matrix"], d["neutral"]["matrix"])
        print(
            "Avoid to follow by model",
            d["match"]["per_model_avoid_to_follow"],
            "questions",
            d["match"]["questions_avoid_to_follow"],
        )
        for r in [
            d["match"]["avoid_to_follow"],
            d["key"]["minus_neutral"],
            d["foil"]["minus_neutral"],
        ]:
            print(np.round(np.array(r) * 100, 3))
        print("Foil losses/gains", d["foil"]["losses"], d["foil"]["gains"])


if __name__ == "__main__":
    run()
