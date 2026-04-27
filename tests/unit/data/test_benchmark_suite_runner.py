"""Tests for running benchmark suites from manifests."""

from __future__ import annotations

from pathlib import Path

from eml_sr.data import BenchmarkSuiteResult, run_benchmark_suite
from eml_sr.search import SearchConfig
from eml_sr.stabilization import SoftClippingStrategy


def test_run_benchmark_suite_executes_manifest_cases(tmp_path: Path) -> None:
    dataset_root = tmp_path / "datasets"
    dataset_root.mkdir()
    (dataset_root / "constant.csv").write_text("x,target\n0,1\n1,1\n2,1\n3,1\n", encoding="utf-8")
    manifest_path = tmp_path / "manifest.csv"
    manifest_path.write_text(
        "name,dataset,target_column,feature_columns,expected_formula,train_fraction,split_seed,success_rmse,min_valid_ratio\n"
        "constant-one,constant.csv,target,x,1,0.5,3,1e-9,1.0\n",
        encoding="utf-8",
    )
    config = SearchConfig(
        variables=("x",),
        population_size=12,
        generations=3,
        max_depth=2,
        random_seed=5,
    )

    suite = run_benchmark_suite(
        manifest_path=manifest_path,
        dataset_root=dataset_root,
        config=config,
        strategy=SoftClippingStrategy(),
        required_successes=1,
    )

    assert isinstance(suite, BenchmarkSuiteResult)
    assert suite.total_cases == 1
    assert suite.successful_cases == 1
    assert suite.case_results[0].case_name == "constant-one"


def test_run_benchmark_suite_can_use_case_specific_variables(tmp_path: Path) -> None:
    dataset_root = tmp_path / "datasets"
    dataset_root.mkdir()
    (dataset_root / "case_x.csv").write_text("x,target\n0,0\n1,1\n2,2\n", encoding="utf-8")
    (dataset_root / "case_y.csv").write_text("y,target\n0,0\n1,1\n2,2\n", encoding="utf-8")
    manifest_path = tmp_path / "manifest.csv"
    manifest_path.write_text(
        "name,dataset,target_column,feature_columns,expected_formula,train_fraction,split_seed,success_rmse,min_valid_ratio\n"
        "case-x,case_x.csv,target,x,x,0.5,3,1e-9,1.0\n"
        "case-y,case_y.csv,target,y,y,0.5,3,1e-9,1.0\n",
        encoding="utf-8",
    )
    config = SearchConfig(
        variables=("x",),
        population_size=12,
        generations=3,
        max_depth=2,
        random_seed=5,
    )

    suite = run_benchmark_suite(
        manifest_path=manifest_path,
        dataset_root=dataset_root,
        config=config,
        strategy=SoftClippingStrategy(),
        required_successes=2,
        use_case_features=True,
    )

    assert suite.total_cases == 2
    assert suite.successful_cases == 2
    assert suite.case_results[0].compiled_expression.human_readable == "x"
    assert suite.case_results[1].compiled_expression.human_readable == "y"
