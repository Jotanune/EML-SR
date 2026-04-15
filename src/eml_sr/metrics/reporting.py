"""Regression and stability metrics for EML-SR experiments."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Iterable

from eml_sr.stabilization import EvaluationResult


@dataclass(frozen=True, slots=True)
class StabilityReport:
    """Aggregate validity and event counts over multiple evaluations."""

    total_evaluations: int
    valid_evaluations: int
    valid_ratio: float
    event_counts: dict[str, int]


def rmse(y_true: Iterable[float], y_pred: Iterable[float]) -> float:
    """Compute the root mean squared error for two aligned sequences."""

    true_values = tuple(float(value) for value in y_true)
    predicted_values = tuple(float(value) for value in y_pred)
    if len(true_values) != len(predicted_values):
        raise ValueError("rmse inputs must have the same length.")
    if not true_values:
        raise ValueError("rmse requires at least one value.")

    squared_error = sum((truth - prediction) ** 2 for truth, prediction in zip(true_values, predicted_values, strict=True))
    return math.sqrt(squared_error / len(true_values))


def stability_report(results: Iterable[EvaluationResult]) -> StabilityReport:
    """Summarize stability diagnostics across many evaluations."""

    result_list = tuple(results)
    if not result_list:
        raise ValueError("stability_report requires at least one evaluation result.")

    valid_evaluations = sum(1 for result in result_list if result.is_valid)
    event_counter: Counter[str] = Counter()
    for result in result_list:
        event_counter.update(result.events)

    return StabilityReport(
        total_evaluations=len(result_list),
        valid_evaluations=valid_evaluations,
        valid_ratio=valid_evaluations / len(result_list),
        event_counts=dict(event_counter),
    )


__all__ = ["StabilityReport", "rmse", "stability_report"]
