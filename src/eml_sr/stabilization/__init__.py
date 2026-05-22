"""Numerical stabilization strategies for EML evaluation."""

from __future__ import annotations

from eml_sr.stabilization.batch import evaluate_expression_numpy
from eml_sr.stabilization.jax_eval import evaluate_expression_jax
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
    "evaluate_expression_jax",
]
