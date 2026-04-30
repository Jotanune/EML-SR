"""Tests for materializing Feynman benchmark datasets from equation catalogs."""

from __future__ import annotations

import csv
from pathlib import Path

from eml_sr.data import (
    generate_feynman_catalog_manifest,
    load_feynman_equation_catalog,
    materialize_feynman_datasets,
)


def test_load_feynman_equation_catalog_parses_variable_ranges(tmp_path: Path) -> None:
    catalog_path = tmp_path / "FeynmanEquations.csv"
    catalog_path.write_text(
        "Filename,Number,Output,Formula,# variables,v1_name,v1_low,v1_high,v2_name,v2_low,v2_high\n"
        "I.1,1,f,x+y,2,x,1,2,y,3,4\n"
        ",,,,,,,,,,\n",
        encoding="utf-8",
    )

    specs = load_feynman_equation_catalog(catalog_path)

    assert len(specs) == 1
    assert specs[0].filename == "I.1"
    assert specs[0].output_name == "f"
    assert specs[0].formula == "x+y"
    assert tuple(variable.name for variable in specs[0].variables) == ("x", "y")
    assert specs[0].variables[0].low == 1.0
    assert specs[0].variables[1].high == 4.0


def test_materialize_feynman_datasets_and_manifest_from_catalog(tmp_path: Path) -> None:
    catalog_path = tmp_path / "FeynmanEquations.csv"
    catalog_path.write_text(
        "Filename,Number,Output,Formula,# variables,v1_name,v1_low,v1_high\n"
        "I.6.2a,1,f,exp(-theta**2/2)/sqrt(2*pi),1,theta,1,3\n",
        encoding="utf-8",
    )
    specs = load_feynman_equation_catalog(catalog_path)
    output_dir = tmp_path / "datasets"
    manifest_path = tmp_path / "manifest.csv"

    written = materialize_feynman_datasets(specs=specs, output_dir=output_dir, sample_count=5, random_seed=7)
    generate_feynman_catalog_manifest(specs=specs, manifest_path=manifest_path)

    assert written == 1
    dataset_path = output_dir / "I.6.2a.csv"
    with dataset_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 5
    assert set(rows[0].keys()) == {"theta", "target"}

    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        manifest_rows = list(csv.DictReader(handle))

    assert manifest_rows == [
        {
            "name": "I.6.2a",
            "dataset": "I.6.2a.csv",
            "target_column": "target",
            "feature_columns": "theta",
            "expected_formula": "exp(-theta**2/2)/sqrt(2*pi)",
            "train_fraction": "0.8",
            "split_seed": "0",
            "success_rmse": "1e-06",
            "min_valid_ratio": "1.0",
        }
    ]
