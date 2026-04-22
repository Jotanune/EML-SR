"""Integration tests for the Feynman manifest generation script."""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path


def test_generate_feynman_manifest_script(tmp_path: Path) -> None:
    dataset_root = tmp_path / "feynman"
    dataset_root.mkdir()
    (dataset_root / "case_a.csv").write_text("x,target\n0,1\n1,1\n", encoding="utf-8")
    manifest_path = tmp_path / "manifest.csv"

    subprocess.run(
        [
            sys.executable,
            "scripts\\generate_feynman_manifest.py",
            str(dataset_root),
            "--output",
            str(manifest_path),
        ],
        check=True,
        cwd=Path(__file__).resolve().parents[2],
    )

    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 1
    assert rows[0]["name"] == "case_a"
    assert rows[0]["dataset"] == "case_a.csv"
