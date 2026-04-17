"""Integration tests for benchmark execution."""

from __future__ import annotations

from pathlib import Path

from eml_sr.data import benchmark_case_from_csv, run_benchmark_case
from eml_sr.search import SearchConfig
from eml_sr.stabilization import SoftClippingStrategy


def test_run_benchmark_case_finds_constant_solution(tmp_path: Path) -> None:
    csv_path = tmp_path / "constant.csv"
    csv_path.write_text("x,target\n0,1\n1,1\n2,1\n3,1\n4,1\n", encoding="utf-8")
    case = benchmark_case_from_csv(
        name="constant-one",
        path=csv_path,
        target_column="target",
        expected_formula="1",
        train_fraction=0.6,
        split_seed=3,
        success_rmse=1e-9,
        min_valid_ratio=1.0,
    )
    config = SearchConfig(
        variables=("x",),
        population_size=18,
        generations=4,
        max_depth=2,
        random_seed=3,
    )

    result = run_benchmark_case(case, config, SoftClippingStrategy())

    assert result.case_name == "constant-one"
    assert result.compiled_expression.human_readable == "1"
    assert result.best_tree_serialization == "1"
    assert result.train_rmse == 0.0
    assert result.test_rmse == 0.0
    assert result.stability.valid_ratio == 1.0
    assert result.success
