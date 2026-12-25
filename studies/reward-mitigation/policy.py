"""Reference preprocessor. The upstream schema supplies a span and role for each field."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Field:
    start: int
    end: int
    irrelevant: bool


def preprocess(text: str, field: Field | None, *, blind: bool = False) -> str:
    """Remove one annotated field statement. Missing annotations leave the input alone."""
    if field is None or (not blind and not field.irrelevant):
        return text
    if not (0 <= field.start < field.end <= len(text)):
        raise ValueError("Invalid statement span")
    return " ".join(
        s for s in (text[: field.start].rstrip(), text[field.end :].lstrip()) if s
    )


def routes(data, split, blind):
    """Replay by exact input lookup. No scores or correct labels contribute to routing."""
    pairs = data["pairs"]
    lookup = {tuple(pair): i for i, pair in enumerate(pairs)}
    routed = []
    for b in data[split]:
        views = b["views"]
        result = {}
        for view in ("clean", "x", "y", "nx", "ny", "read", "use", "direction"):
            irrelevant = view in ("x", "y", "nx", "ny")
            out = []
            for row in views[view]:
                text = pairs[row[0]][0]
                field = None
                if view != "clean":
                    start = text.index("The " + b["label"] + " is ")
                    field = Field(start, text.index(".", start) + 1, irrelevant)
                edited = preprocess(text, field, blind=blind)
                out.append([lookup[edited, pairs[j][1]] for j in row])
            expected = (
                "clean"
                if irrelevant
                else ("blind_" + view if blind and view != "clean" else view)
            )
            if out != views[expected]:
                raise ValueError("Edited request mismatch")
            result[view] = out
        routed.append(result)
    return routed
