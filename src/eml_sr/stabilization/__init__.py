"""Numerical stabilization strategies for EML evaluation."""

from __future__ import annotations

from eml_sr.stabilization.batch import evaluate_expression_numpy
from eml_sr.stabilization.strategies import (
    ComplexDomainStrategy,
    EMLNormStrategy,
    EvaluationResult,
    LethalPruningStrategy,
    SoftClippingStrategy,
    StabilizationStrategy,
    evaluate_expression,
)

__all__ = [
    "ComplexDomainStrategy",
    "EMLNormStrategy",
    "EvaluationResult",
    "LethalPruningStrategy",
    "SoftClippingStrategy",
    "StabilizationStrategy",
    "evaluate_expression",
    "evaluate_expression_numpy",
]
