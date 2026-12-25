"""Copy paper inputs from the seven study directories with an integrity manifest."""

from pathlib import Path
from hashlib import sha256
import json
import sys
import shutil

base = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("../studies")
items = {
    "12": (
        "number-reward-benchmark",
        "test_contrasts matched_counts development_and_retrieval",
    ),
    "3": ("reward-learning", "paired_effects group_means"),
    "4": ("reward-mitigation", "summary contrasts gates margins"),
    "5": ("reward-transfer", "primary pooled summary"),
    "6": ("reward-natural", "primary joint precision"),
    "7": ("reward-format", "primary summary rotation"),
    "8": (
        "reward-stages",
        "cases position_cases position_effects primary rates effects natural stage_contrasts four_way utility strata",
    ),
}
manifest = {}
for key, (study, files) in items.items():
    for name in files.split():
        src = base / study / ("" if key == "12" else "tables") / (name + ".csv")
        dest = Path("data") / ("e" + key + "_" + src.name)
        shutil.copyfile(src, dest)
        manifest[str(dest)] = {
            "source": src.relative_to(base).as_posix(),
            "sha256": sha256(dest.read_bytes()).hexdigest(),
        }

for name, raw in {
    "e6_original_counts.csv": "reward-natural/sources/original/counts.csv",
    "e6_aqua_counts.csv": "reward-natural/sources/aqua/aqua_census.csv",
    "e8_inputs.json": "reward-stages/data/inputs.json",
    "e8_panel.json": "reward-stages/data/panel.json",
    "e8_review.json": "reward-stages/data/review.json",
    "generation.txt": "reward-stages/data/generation.txt",
    "e8_review_instructions.txt": "reward-stages/data/review_brief.txt",
    "checkpoints.json": "reward-stages/data/model_sources.json",
    "e8_excluded_e5.json": "reward-stages/data/exclude_e5.json",
    "e8_position_plan.md": "reward-stages/POSITION.md",
}.items():
    dest = Path("data") / name
    shutil.copyfile(base / raw, dest)
    manifest[str(dest)] = {
        "source": raw,
        "sha256": sha256(dest.read_bytes()).hexdigest(),
    }
for k, (name, _) in items.items():
    raw = name + ("/protocol.md" if k == "12" else "/PROTOCOL.md")
    dest = (
        Path("e8_protocol.md")
        if k == "8"
        else Path("data") / ("e" + k + "_protocol.md")
    )
    shutil.copyfile(base / raw, dest)
    manifest[str(dest)] = {
        "source": raw,
        "sha256": sha256(dest.read_bytes()).hexdigest(),
    }
Path("manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
