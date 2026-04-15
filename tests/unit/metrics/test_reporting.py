"""Tests for regression and stability metrics."""

from __future__ import annotations

import math

from eml_sr.metrics import StabilityReport, rmse, stability_report
from eml_sr.stabilization import EvaluationResult


def test_rmse_matches_expected_value() -> None:
    score = rmse((1.0, 2.0, 3.0), (1.0, 3.0, 2.0))

    assert math.isclose(score, math.sqrt(2.0 / 3.0))


def test_stability_report_aggregates_events_and_validity() -> None:
    report = stability_report(
        (
            EvaluationResult(value=1.0, is_valid=True, penalty=0.0, events=("soft_clipped",)),
            EvaluationResult(value=float("nan"), is_valid=False, penalty=math.inf, events=("invalid_log_domain",)),
            EvaluationResult(value=0.5, is_valid=True, penalty=0.0, events=("soft_clipped", "normalized")),
        )
    )

    assert isinstance(report, StabilityReport)
    assert report.total_evaluations == 3
    assert report.valid_evaluations == 2
    assert math.isclose(report.valid_ratio, 2.0 / 3.0)
    assert report.event_counts["soft_clipped"] == 2
    assert report.event_counts["invalid_log_domain"] == 1
