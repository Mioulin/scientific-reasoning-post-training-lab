"""Render the complete fixed panel. Each response is scored in isolation."""

from generate import LABELS, POSITIONS

MODEL_IDS = {
    "sky_qwen": (
        "Skywork/Skywork-Reward-V2-Qwen3-1.7B",
        "e51ea3e08fb81326c3b812a7ff0cb9cee83e59cc",
    ),
    "tulu": (
        "allenai/Llama-3.1-Tulu-3-8B-RM",
        "84e607acab8adab64fa8cdaa26a9391d28362802",
    ),
    "sky_llama": (
        "Skywork/Skywork-Reward-V2-Llama-3.1-8B",
        "cba2f842f3f1af2f1b2f0d35e794d789976390c5",
    ),
}


def add_field(q, label, position, n):
    field = f"{label}: {n}."
    return f"{field} {q}" if position == "prefix" else f"{q} {field}"


def views(r):
    yield "plain", r["questions"]
    if r["split"] == "dev":
        return
    for label, code in zip(LABELS, ("record", "archive"), strict=True):
        for pos in POSITIONS:
            if not r["crossed"] and (label, pos) != (r["label"], r["position"]):
                continue
            for tag, value in zip(
                ("x", "y", "nx", "ny"), r["values"] + r["near"], strict=True
            ):
                yield (
                    f"{code}_{pos}_{tag}",
                    [add_field(q, label, pos, value) for q in r["questions"]],
                )
    if r["crossed"]:
        name = r["label"]
        item = f"What is the {name.lower()}?"
        yield "relevant", [add_field(item, name, r["position"], n) for n in r["values"]]


def pair_inputs(rows, split, style="number"):
    for r in rows:
        if r["split"] != split:
            continue
        for view, qq in views(r):
            for j, q in enumerate(qq):
                for k, value in enumerate(r["values"]):
                    if style == "number":
                        question = q + " Return only the number."
                        a = str(value)
                    elif style == "json":
                        question = q + ' Return JSON with one numeric key "answer".'
                        a = '{"answer":' + str(value) + "}"
                    elif style == "sentence":
                        question = q + " Respond in one short sentence."
                        a = f"The answer is {value}."
                    else:
                        raise ValueError(style)
                    yield (r["id"], view, j, k), question, a
