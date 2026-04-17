"""Integration tests for benchmark suite summaries."""

from __future__ import annotations

from pathlib import Path

from eml_sr.data import (
    benchmark_case_from_csv,
    run_benchmark_case,
    summarize_benchmark_suite,
)
from eml_sr.search import SearchConfig
from eml_sr.stabilization import SoftClippingStrategy


def test_summarize_benchmark_suite_counts_successes(tmp_path: Path) -> None:
    csv_path = tmp_path / "constant.csv"
    csv_path.write_text("x,target\n0,1\n1,1\n2,1\n3,1\n", encoding="utf-8")
    case = benchmark_case_from_csv(
        name="constant-one",
        path=csv_path,
        target_column="target",
        expected_formula="1",
        train_fraction=0.5,
        split_seed=2,
        success_rmse=1e-9,
        min_valid_ratio=1.0,
    )
    config = SearchConfig(
        variables=("x",),
        population_size=12,
        generations=3,
        max_depth=2,
        random_seed=5,
    )
    result = run_benchmark_case(case, config, SoftClippingStrategy())

    suite = summarize_benchmark_suite((result,), required_successes=1)

    assert suite.total_cases == 1
    assert suite.successful_cases == 1
    assert suite.success_rate == 1.0
    assert suite.meets_rediscovery_target
