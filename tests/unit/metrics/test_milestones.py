"""Tests for project milestone validation utilities."""

from __future__ import annotations

from pathlib import Path

from eml_sr.metrics import (
    MilestoneReport,
    ProjectMilestoneStatus,
    evaluate_depth_stability,
    run_controlled_benchmark_suite,
)
from eml_sr.search import SearchConfig
from eml_sr.stabilization import SoftClippingStrategy


def test_evaluate_depth_stability_handles_depth_ten_chain() -> None:
    result = evaluate_depth_stability(
        variable="x",
        depth=10,
        sample={"x": 10.0},
        strategy=SoftClippingStrategy(),
    )

    assert isinstance(result, ProjectMilestoneStatus)
    assert result.target_depth == 10
    assert result.achieved_depth == 10
    assert result.is_valid
    assert result.is_finite
    assert "soft_clipped" in result.events


def test_run_controlled_benchmark_suite_reports_success(tmp_path: Path) -> None:
    constant_path = tmp_path / "constant.csv"
    constant_path.write_text("x,target\n0,1\n1,1\n2,1\n3,1\n", encoding="utf-8")
    identity_path = tmp_path / "identity.csv"
    identity_path.write_text("x,target\n0,0\n1,1\n2,2\n3,3\n", encoding="utf-8")
    manifest_path = tmp_path / "controlled_manifest.csv"
    manifest_path.write_text(
        "name,dataset,target_column,expected_formula,train_fraction,split_seed,success_rmse,min_valid_ratio\n"
        "constant-one,constant.csv,target,1,0.5,5,1e-9,1.0\n"
        "identity-x,identity.csv,target,x,0.5,5,1e-9,1.0\n",
        encoding="utf-8",
    )
    config = SearchConfig(
        variables=("x",),
        population_size=12,
        generations=3,
        max_depth=2,
        random_seed=5,
    )

    report = run_controlled_benchmark_suite(
        manifest_path=manifest_path,
        dataset_root=tmp_path,
        config=config,
        strategy=SoftClippingStrategy(),
        required_successes=2,
    )

    assert isinstance(report, MilestoneReport)
    assert report.controlled_suite.total_cases == 2
    assert report.controlled_suite.successful_cases == 2
    assert report.controlled_suite.meets_rediscovery_target
    assert report.controlled_rmse_achieved
    assert not report.feynman_rediscovery_achieved
