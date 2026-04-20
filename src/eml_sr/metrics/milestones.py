"""Milestone validation helpers for EML-SR."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from eml_sr.ast import ConstantOne, EMLNode, Expression, VariableLeaf
from eml_sr.data import BenchmarkSuiteResult, load_benchmark_cases_from_manifest, run_benchmark_case, summarize_benchmark_suite
from eml_sr.search import SearchConfig
from eml_sr.stabilization import StabilizationStrategy, evaluate_expression


@dataclass(frozen=True, slots=True)
class ProjectMilestoneStatus:
    """Outcome of the depth-stability validation target."""

    target_depth: int
    achieved_depth: int
    is_valid: bool
    is_finite: bool
    value: float | complex
    events: tuple[str, ...]
    tree_serialization: str


@dataclass(frozen=True, slots=True)
class MilestoneReport:
    """Repository-level milestone summary."""

    controlled_suite: BenchmarkSuiteResult
    controlled_rmse_achieved: bool
    feynman_rediscovery_achieved: bool


def evaluate_depth_stability(
    variable: str,
    depth: int,
    sample: Mapping[str, float],
    strategy: StabilizationStrategy,
) -> ProjectMilestoneStatus:
    """Build a deep EML chain and verify stable evaluation at the requested depth."""

    if depth < 1:
        raise ValueError("depth must be at least 1.")

    tree = _build_right_constant_chain(variable=variable, depth=depth)
    result = evaluate_expression(tree, sample, strategy)
    is_finite = _is_finite_numeric(result.value)
    return ProjectMilestoneStatus(
        target_depth=depth,
        achieved_depth=tree.depth(),
        is_valid=result.is_valid,
        is_finite=is_finite,
        value=result.value,
        events=result.events,
        tree_serialization=tree.serialize(),
    )


def run_controlled_benchmark_suite(
    manifest_path: str | Path,
    dataset_root: str | Path,
    config: SearchConfig,
    strategy: StabilizationStrategy,
    required_successes: int = 1,
) -> MilestoneReport:
    """Run a manifest-defined controlled benchmark suite and summarize success."""

    cases = load_benchmark_cases_from_manifest(manifest_path, dataset_root)
    results = tuple(run_benchmark_case(case, config, strategy) for case in cases)
    suite = summarize_benchmark_suite(results, required_successes=required_successes)
    return MilestoneReport(
        controlled_suite=suite,
        controlled_rmse_achieved=suite.meets_rediscovery_target,
        feynman_rediscovery_achieved=False,
    )


def _build_right_constant_chain(variable: str, depth: int) -> Expression:
    expression: Expression = VariableLeaf(variable)
    for _ in range(depth):
        expression = EMLNode(expression, ConstantOne())

    return expression


def _is_finite_numeric(value: float | complex) -> bool:
    if isinstance(value, complex):
        return math.isfinite(value.real) and math.isfinite(value.imag)

    return math.isfinite(value)


__all__ = [
    "MilestoneReport",
    "ProjectMilestoneStatus",
    "evaluate_depth_stability",
    "run_controlled_benchmark_suite",
]
