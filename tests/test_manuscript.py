"""Check the publication against study data without modifying either snapshot."""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"


def test_manuscript_inputs_match_studies():
    manifest = json.loads((PAPER / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest) == 46
    for name, record in manifest.items():
        data = (PAPER / name).read_bytes()
        assert data == (ROOT / "studies" / record["source"]).read_bytes(), name
        assert hashlib.sha256(data).hexdigest() == record["sha256"], name


def test_manuscript_tables(tmp_path):
    scratch = shutil.copytree(PAPER, tmp_path / "paper")
    subprocess.run([sys.executable, "check_tables.py"], cwd=scratch, check=True)
    before = json.loads((PAPER / "derived.json").read_text(encoding="utf-8"))
    after = json.loads((scratch / "derived.json").read_text(encoding="utf-8"))
    assert before["format"]["match"]["matrix"] == after["format"]["match"]["matrix"]
    assert before["placement"]["match"]["matrix"] == after["placement"]["match"]["matrix"]
