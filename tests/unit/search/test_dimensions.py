"""Unit tests for EML physical dimension matching and propagation."""

from __future__ import annotations

import numpy as np
import pytest

from eml_sr.ast import ConstantOne, ConstantLeaf, EMLNode, VariableLeaf
from eml_sr.search.engine import (
    _eml_add,
    _eml_sub,
    _eml_neg,
    _eml_inv,
    build_product_macro,
    build_division_macro,
    build_cosine_macro,
    build_sine_macro,
    build_power_macro,
)
from eml_sr.search.dimensions import (
    propagate_dimensions,
    load_feynman_units,
    is_add,
    is_sub,
    is_product,
    is_division,
    is_sine,
    is_cosine,
    is_power,
)


@pytest.fixture
def dummy_var_dims() -> dict[str, np.ndarray]:
    """Define basic test dimensions:
    x: Length [1, 0, 0, 0, 0]
    y: Length [1, 0, 0, 0, 0]
    t: Time   [0, 1, 0, 0, 0]
    m: Mass   [0, 0, 1, 0, 0]
    theta: Angle/adimensional [0, 0, 0, 0, 0]
    """
    return {
        "x": np.array([1.0, 0.0, 0.0, 0.0, 0.0]),
        "y": np.array([1.0, 0.0, 0.0, 0.0, 0.0]),
        "t": np.array([0.0, 1.0, 0.0, 0.0, 0.0]),
        "m": np.array([0.0, 0.0, 1.0, 0.0, 0.0]),
        "theta": np.array([0.0, 0.0, 0.0, 0.0, 0.0]),
    }


def test_propagate_dimensions_leaves(dummy_var_dims) -> None:
    # Variables
    assert np.allclose(propagate_dimensions(VariableLeaf("x"), dummy_var_dims), [1, 0, 0, 0, 0])
    assert np.allclose(propagate_dimensions(VariableLeaf("t"), dummy_var_dims), [0, 1, 0, 0, 0])
    # Unlisted variable defaults to dimensionless
    assert np.allclose(propagate_dimensions(VariableLeaf("unknown"), dummy_var_dims), [0, 0, 0, 0, 0])

    # Constants
    assert np.allclose(propagate_dimensions(ConstantOne(), dummy_var_dims), [0, 0, 0, 0, 0])
    assert np.allclose(propagate_dimensions(ConstantLeaf(4.2), dummy_var_dims), [0, 0, 0, 0, 0])


def test_propagate_dimensions_addition_subtraction(dummy_var_dims) -> None:
    # Sum/sub of variables with matching units (x + y, x - y)
    tree_add = _eml_add(VariableLeaf("x"), VariableLeaf("y"))
    tree_sub = _eml_sub(VariableLeaf("x"), VariableLeaf("y"))

    assert np.allclose(propagate_dimensions(tree_add, dummy_var_dims), [1, 0, 0, 0, 0])
    assert np.allclose(propagate_dimensions(tree_sub, dummy_var_dims), [1, 0, 0, 0, 0])

    # Mismatched addition (x + t: Length + Time)
    tree_mismatch = _eml_add(VariableLeaf("x"), VariableLeaf("t"))
    with pytest.raises(ValueError, match="Dimensional mismatch in Addition"):
        propagate_dimensions(tree_mismatch, dummy_var_dims)

    # Negation (-x) => propagates Length
    tree_neg = _eml_neg(VariableLeaf("x"))
    assert np.allclose(propagate_dimensions(tree_neg, dummy_var_dims), [1, 0, 0, 0, 0])


def test_propagate_dimensions_product_division(dummy_var_dims) -> None:
    # Product (m * x) => Mass * Length => [1, 0, 1, 0, 0]
    tree_prod = build_product_macro(VariableLeaf("m"), VariableLeaf("x"))
    assert np.allclose(propagate_dimensions(tree_prod, dummy_var_dims), [1, 0, 1, 0, 0])

    # Division (x / t) => Velocity => [1, -1, 0, 0, 0]
    tree_div = build_division_macro(VariableLeaf("x"), VariableLeaf("t"))
    assert np.allclose(propagate_dimensions(tree_div, dummy_var_dims), [1, -1, 0, 0, 0])

    # Inverse (1/t) => Frequency => [0, -1, 0, 0, 0]
    tree_inv = _eml_inv(VariableLeaf("t"))
    assert np.allclose(propagate_dimensions(tree_inv, dummy_var_dims), [0, -1, 0, 0, 0])


def test_propagate_dimensions_power(dummy_var_dims) -> None:
    # Power (x^3) => Length^3 => [3, 0, 0, 0, 0]
    tree_pow = build_power_macro(VariableLeaf("x"), 3.0)
    assert np.allclose(propagate_dimensions(tree_pow, dummy_var_dims), [3, 0, 0, 0, 0])


def test_propagate_dimensions_sine_cosine(dummy_var_dims) -> None:
    # Sine of dimensionless argument (theta) => [0, 0, 0, 0, 0]
    tree_sin_ok = build_sine_macro(VariableLeaf("theta"))
    assert np.allclose(propagate_dimensions(tree_sin_ok, dummy_var_dims), [0, 0, 0, 0, 0])

    # Sine of dimensional argument (x: Length) => ValueError
    tree_sin_bad = build_sine_macro(VariableLeaf("x"))
    with pytest.raises(ValueError, match="Sine argument must be dimensionless"):
        propagate_dimensions(tree_sin_bad, dummy_var_dims)


def test_propagate_dimensions_raw_fallback(dummy_var_dims) -> None:
    # Raw EMLNode with dimensionless children (EMLNode(ConstantOne, theta)) => [0, 0, 0, 0, 0]
    tree_raw_ok = EMLNode(ConstantOne(), VariableLeaf("theta"))
    assert np.allclose(propagate_dimensions(tree_raw_ok, dummy_var_dims), [0, 0, 0, 0, 0])

    # Raw EMLNode with dimensional child => ValueError
    tree_raw_bad = EMLNode(ConstantOne(), VariableLeaf("x"))
    with pytest.raises(ValueError, match="Raw EMLNode arguments must be dimensionless"):
        propagate_dimensions(tree_raw_bad, dummy_var_dims)


def test_propagate_dimensions_chameleon_constants(dummy_var_dims) -> None:
    # x + Constant(5.0) => Length + Wildcard => Length
    tree_add_const = _eml_add(VariableLeaf("x"), ConstantLeaf(5.0))
    assert np.allclose(propagate_dimensions(tree_add_const, dummy_var_dims), [1, 0, 0, 0, 0])

    # Constant(10.0) + y => Wildcard + Length => Length
    tree_add_const2 = _eml_add(ConstantLeaf(10.0), VariableLeaf("y"))
    assert np.allclose(propagate_dimensions(tree_add_const2, dummy_var_dims), [1, 0, 0, 0, 0])

    # (x + Constant(5.0)) - Constant(1.0) => Length
    tree_compound = _eml_sub(tree_add_const, ConstantLeaf(1.0))
    assert np.allclose(propagate_dimensions(tree_compound, dummy_var_dims), [1, 0, 0, 0, 0])
