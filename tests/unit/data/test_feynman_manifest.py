"""Tests for generating Feynman-style benchmark manifests."""

from __future__ import annotations

import csv
from pathlib import Path

from eml_sr.data import generate_feynman_manifest


def test_generate_feynman_manifest_from_directory_structure(tmp_path: Path) -> None:
    dataset_root = tmp_path / "feynman"
    dataset_root.mkdir()
    (dataset_root / "I.6.2a.csv").write_text("x,target\n0,0\n1,1\n", encoding="utf-8")
    (dataset_root / "I.12.1.csv").write_text("x,y,target\n0,1,1\n1,2,3\n", encoding="utf-8")

    manifest_path = tmp_path / "feynman_manifest.csv"
    written = generate_feynman_manifest(dataset_root=dataset_root, manifest_path=manifest_path)

    assert written == 2
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 2
    assert rows[0]["name"] == "I.12.1"
    assert rows[0]["dataset"] == "I.12.1.csv"
    assert rows[0]["feature_columns"] == "x,y"
    assert rows[0]["target_column"] == "target"
    assert rows[1]["name"] == "I.6.2a"
    assert rows[1]["feature_columns"] == "x"
