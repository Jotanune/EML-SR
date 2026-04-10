"""Tests for stabilization strategies over EML trees."""

from __future__ import annotations

import math

from eml_sr.ast import ConstantOne, EMLNode, VariableLeaf
from eml_sr.stabilization import (
    ComplexDomainStrategy,
    EMLNormStrategy,
    LethalPruningStrategy,
    SoftClippingStrategy,
    evaluate_expression,
)


def build_overflow_prone_tree() -> EMLNode:
    return EMLNode(EMLNode(VariableLeaf("x"), ConstantOne()), ConstantOne())


def test_soft_clipping_strategy_keeps_overflow_prone_tree_finite() -> None:
    result = evaluate_expression(
        build_overflow_prone_tree(),
        {"x": 10.0},
        SoftClippingStrategy(output_limit=10.0),
    )

    assert result.is_valid
    assert math.isfinite(result.value)
    assert "soft_clipped" in result.events


def test_complex_domain_strategy_tracks_imaginary_penalty() -> None:
    result = evaluate_expression(
        EMLNode(VariableLeaf("x"), VariableLeaf("y")),
        {"x": 0.0, "y": -1.0},
        ComplexDomainStrategy(imaginary_penalty=25.0),
    )

    assert isinstance(result.value, complex)
    assert not result.is_valid
    assert result.penalty > 0.0
    assert "complex_promotion" in result.events


def test_lethal_pruning_strategy_rejects_invalid_log_inputs() -> None:
    result = evaluate_expression(
        EMLNode(VariableLeaf("x"), VariableLeaf("y")),
        {"x": 1.0, "y": 0.0},
        LethalPruningStrategy(),
    )

    assert not result.is_valid
    assert math.isinf(result.penalty)
    assert "invalid_log_domain" in result.events


def test_eml_norm_strategy_records_normalization_metadata() -> None:
    result = evaluate_expression(
        build_overflow_prone_tree(),
        {"x": 10.0},
        EMLNormStrategy(output_limit=10.0),
    )

    assert result.is_valid
    assert math.isfinite(result.value)
    assert "normalized" in result.events
    assert result.metadata["normalization_steps"] >= 1
