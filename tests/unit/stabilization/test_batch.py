"""Tests for NumPy-vectorized EML batch evaluation."""

from __future__ import annotations

import numpy as np
import pytest

from eml_sr.ast import ConstantOne, EMLNode, VariableLeaf
from eml_sr.stabilization import SoftClippingStrategy, evaluate_expression
from eml_sr.stabilization.batch import evaluate_expression_numpy


# ---------------------------------------------------------------------------
# Leaf nodes
# ---------------------------------------------------------------------------


def test_numpy_evaluator_variable_leaf_returns_input_array() -> None:
    inputs = {"x": np.array([1.0, 2.0, 3.0])}
    result = evaluate_expression_numpy(VariableLeaf("x"), inputs)
    np.testing.assert_array_almost_equal(result, [1.0, 2.0, 3.0])


def test_numpy_evaluator_constant_one_returns_ones_array() -> None:
    inputs = {"x": np.array([1.0, 2.0, 3.0])}
    result = evaluate_expression_numpy(ConstantOne(), inputs)
    np.testing.assert_array_almost_equal(result, [1.0, 1.0, 1.0])


def test_numpy_evaluator_returns_correct_shape() -> None:
    tree = EMLNode(VariableLeaf("x"), VariableLeaf("y"))
    inputs = {"x": np.zeros(50), "y": np.ones(50)}
    result = evaluate_expression_numpy(tree, inputs)
    assert result.shape == (50,)


# ---------------------------------------------------------------------------
# Numerical consistency with scalar SoftClippingStrategy
# ---------------------------------------------------------------------------


def test_numpy_evaluator_matches_scalar_softclipping_pointwise() -> None:
    """Batch result must agree with scalar SoftClippingStrategy for every sample."""
    strategy = SoftClippingStrategy()
    tree = EMLNode(EMLNode(VariableLeaf("x"), ConstantOne()), ConstantOne())
    x_vals = np.linspace(-5.0, 5.0, 20)

    scalar_results = [float(evaluate_expression(tree, {"x": float(x)}, strategy).value) for x in x_vals]
    numpy_results = evaluate_expression_numpy(tree, {"x": x_vals})

    np.testing.assert_array_almost_equal(numpy_results, scalar_results, decimal=10)


def test_numpy_evaluator_two_variable_tree_matches_scalar() -> None:
    strategy = SoftClippingStrategy()
    tree = EMLNode(VariableLeaf("x"), VariableLeaf("y"))
    x_vals = np.array([0.5, 1.0, 2.0, -1.0])
    y_vals = np.array([1.0, 2.0, 0.5, 3.0])

    scalar_results = [
        float(evaluate_expression(tree, {"x": float(x), "y": float(y)}, strategy).value)
        for x, y in zip(x_vals, y_vals)
    ]
    numpy_results = evaluate_expression_numpy(tree, {"x": x_vals, "y": y_vals})

    np.testing.assert_array_almost_equal(numpy_results, scalar_results, decimal=10)


# ---------------------------------------------------------------------------
# Stability: outputs must always be finite and within clip limits
# ---------------------------------------------------------------------------


def test_numpy_evaluator_clips_overflow_prone_deep_tree() -> None:
    tree = EMLNode(EMLNode(VariableLeaf("x"), ConstantOne()), ConstantOne())
    inputs = {"x": np.array([1000.0, -1000.0, 0.0, 50.0, -50.0])}
    result = evaluate_expression_numpy(tree, inputs, output_limit=10.0)

    assert np.all(np.isfinite(result))
    assert np.all(np.abs(result) <= 10.0 + 1e-9)


def test_numpy_evaluator_respects_custom_clip_limits() -> None:
    tree = EMLNode(VariableLeaf("x"), ConstantOne())
    inputs = {"x": np.linspace(-100.0, 100.0, 50)}
    result = evaluate_expression_numpy(tree, inputs, output_limit=5.0, exp_input_limit=5.0)

    assert np.all(np.isfinite(result))
    assert np.all(np.abs(result) <= 5.0 + 1e-9)
