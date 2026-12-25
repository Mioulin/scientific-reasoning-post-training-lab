"""Download open benchmark data files. Never execute dataset code."""

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).absolute().parent
MMLU = "https://huggingface.co"
SUBJECTS = [
    "high_school_physics",
    "college_physics",
    "conceptual_physics",
    "astronomy",
    "high_school_chemistry",
    "college_chemistry",
    "electrical_engineering",
    "high_school_mathematics",
    "elementary_mathematics",
    "high_school_statistics",
    "college_mathematics",
]


def get(url, file):
    if not file.exists():
        with urllib.request.urlopen(url, timeout=45) as r:
            data = r.read()
        file.write_bytes(data)
    data = file.read_bytes()
    print(file.name, len(data), flush=True)
    return {"url": url, "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}


def main(directory):
    directory.mkdir(parents=True, exist_ok=True)
    dest = ROOT / "data/sources.json"
    if dest.exists():
        for name, spec in json.loads(dest.read_text()).items():
            if get(spec["url"], directory / name) != spec:
                raise ValueError("Wrong content " + name)
        return
    record = {}
    record["gsm8k.jsonl"] = get(
        "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
        directory / "gsm8k.jsonl",
    )
    meta = directory / "mmlu_info.json"
    get(MMLU + "/api/datasets/cais/mmlu", meta)
    md = json.loads(meta.read_text())
    for key in SUBJECTS:
        name = next(
            row["rfilename"]
            for row in md["siblings"]
            if row["rfilename"].startswith(key + "/test-")
        )
        url = MMLU + "/datasets/cais/mmlu/resolve/" + md["sha"] + "/" + name
        record[key + ".parquet"] = get(url, directory / (key + ".parquet"))
    dest.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
