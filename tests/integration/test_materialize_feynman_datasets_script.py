"""Integration tests for the Feynman dataset materialization CLI."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path


def test_materialize_feynman_datasets_script(tmp_path: Path) -> None:
    catalog_path = tmp_path / "FeynmanEquations.csv"
    catalog_path.write_text(
        "Filename,Number,Output,Formula,# variables,v1_name,v1_low,v1_high,v2_name,v2_low,v2_high\n"
        "I.12.1,8,F,mu*Nn,2,mu,1,5,Nn,1,5\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "datasets"
    manifest_path = tmp_path / "manifest.csv"

    completed = subprocess.run(
        [
            sys.executable,
            "scripts\\materialize_feynman_datasets.py",
            str(catalog_path),
            "--output-dir",
            str(output_dir),
            "--manifest",
            str(manifest_path),
            "--sample-count",
            "4",
            "--random-seed",
            "9",
        ],
        check=True,
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parents[2],
    )

    payload = json.loads(completed.stdout)
    assert payload["catalog_count"] == 1
    assert payload["spec_count"] == 1
    assert payload["written_datasets"] == 1
    assert payload["manifest_path"] == str(manifest_path.resolve())

    with (output_dir / "I.12.1.csv").open("r", encoding="utf-8", newline="") as handle:
        dataset_rows = list(csv.DictReader(handle))
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        manifest_rows = list(csv.DictReader(handle))

    assert len(dataset_rows) == 4
    assert manifest_rows[0]["expected_formula"] == "mu*Nn"
