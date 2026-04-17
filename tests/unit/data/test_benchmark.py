"""Tests for benchmark case loading."""

from __future__ import annotations

from pathlib import Path

from eml_sr.data import BenchmarkCase, benchmark_case_from_csv, load_benchmark_cases_from_manifest


def test_benchmark_case_from_csv_loads_metadata_and_dataset(tmp_path: Path) -> None:
    csv_path = tmp_path / "constant.csv"
    csv_path.write_text("x,target\n0,1\n1,1\n2,1\n3,1\n", encoding="utf-8")

    case = benchmark_case_from_csv(
        name="constant-one",
        path=csv_path,
        target_column="target",
        expected_formula="1",
        train_fraction=0.75,
        split_seed=9,
        success_rmse=1e-6,
        min_valid_ratio=1.0,
    )

    assert isinstance(case, BenchmarkCase)
    assert case.name == "constant-one"
    assert case.expected_formula == "1"
    assert case.dataset.features == ("x",)
    assert case.dataset.targets == (1.0, 1.0, 1.0, 1.0)
    assert case.train_fraction == 0.75
    assert case.split_seed == 9
    assert case.success_rmse == 1e-6
    assert case.min_valid_ratio == 1.0


def test_load_benchmark_cases_from_manifest(tmp_path: Path) -> None:
    dataset_path = tmp_path / "constant.csv"
    dataset_path.write_text("x,target\n0,1\n1,1\n", encoding="utf-8")
    manifest_path = tmp_path / "manifest.csv"
    manifest_path.write_text(
        "name,dataset,target_column,expected_formula,train_fraction,split_seed,success_rmse,min_valid_ratio\n"
        "constant-one,constant.csv,target,1,0.5,4,0.001,1.0\n",
        encoding="utf-8",
    )

    cases = load_benchmark_cases_from_manifest(manifest_path, tmp_path)

    assert len(cases) == 1
    assert cases[0].name == "constant-one"
    assert cases[0].expected_formula == "1"
    assert cases[0].dataset.samples[0] == {"x": 0.0}
