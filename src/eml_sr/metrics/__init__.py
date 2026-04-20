"""Metrics and reporting helpers for EML-SR experiments."""

from __future__ import annotations

from eml_sr.metrics.reporting import StabilityReport, rmse, stability_report

__all__ = [
    "MilestoneReport",
    "ProjectMilestoneStatus",
    "StabilityReport",
    "evaluate_depth_stability",
    "rmse",
    "run_controlled_benchmark_suite",
    "stability_report",
]


def __getattr__(name: str):
    if name in {
        "MilestoneReport",
        "ProjectMilestoneStatus",
        "evaluate_depth_stability",
        "run_controlled_benchmark_suite",
    }:
        from eml_sr.metrics import milestones as _milestones

        return getattr(_milestones, name)

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
