"""Tests for JAX-vectorized EML evaluation and gradients."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from eml_sr.ast import ConstantOne, ConstantLeaf, EMLNode, VariableLeaf
from eml_sr.stabilization import SoftClippingStrategy
from eml_sr.stabilization.batch import evaluate_expression_numpy
from eml_sr.stabilization.jax_eval import evaluate_expression_jax
from eml_sr.search.engine import build_cosine_macro, collect_constants


def test_jax_evaluator_variable_leaf_returns_input_array() -> None:
    inputs = {"x": jnp.array([1.0, 2.0, 3.0])}
    params = jnp.array([])
    result = evaluate_expression_jax(VariableLeaf("x"), inputs, params)
    np.testing.assert_array_almost_equal(result, [1.0, 2.0, 3.0])


def test_jax_evaluator_constant_one_returns_ones_array() -> None:
    inputs = {"x": jnp.array([1.0, 2.0, 3.0])}
    params = jnp.array([])
    result = evaluate_expression_jax(ConstantOne(), inputs, params)
    np.testing.assert_array_almost_equal(result, [1.0, 1.0, 1.0])


def test_jax_evaluator_constant_leaf_returns_param_val() -> None:
    inputs = {"x": jnp.array([1.0, 2.0])}
    params = jnp.array([4.2])
    result = evaluate_expression_jax(ConstantLeaf(0.0), inputs, params)
    np.testing.assert_array_almost_equal(result, [4.2, 4.2])


def test_jax_evaluator_matches_numpy_evaluator() -> None:
    tree = EMLNode(
        EMLNode(VariableLeaf("x"), ConstantLeaf(2.0)),
        EMLNode(ConstantLeaf(-1.5), VariableLeaf("y")),
    )
    inputs_np = {
        "x": np.array([0.5, 1.0, 2.0]),
        "y": np.array([1.0, 2.0, 3.0]),
    }
    inputs_jax = {k: jnp.array(v) for k, v in inputs_np.items()}

    # Check constants in the tree:
    # 2.0 is at idx 0, -1.5 is at idx 1
    params_jax = jnp.array([2.0, -1.5])

    result_np = evaluate_expression_numpy(tree, inputs_np)
    result_jax = evaluate_expression_jax(tree, inputs_jax, params_jax, use_clipping=True)

    np.testing.assert_array_almost_equal(result_jax, result_np, decimal=5)


def test_jax_evaluator_complex_domain_and_structural_constants() -> None:
    # Use cos(x) which contains structural complex constants 1j
    cos_tree = build_cosine_macro(VariableLeaf("x"))

    # check that collect_constants correctly skips 1j
    consts = collect_constants(cos_tree)
    assert len(consts) == 0

    inputs_jax = {"x": jnp.array([0.0, np.pi, 2 * np.pi])}
    params_jax = jnp.array([])

    result_jax = evaluate_expression_jax(cos_tree, inputs_jax, params_jax, use_clipping=False)

    # cos(0) = 1, cos(pi) = -1, cos(2pi) = 1
    # since we evaluated the raw EML tree with use_clipping=False (ComplexDomainStrategy),
    # the returned array is complex-valued: Re(e^{ix}) + i Im(e^{ix})
    np.testing.assert_array_almost_equal(jnp.real(result_jax), [1.0, -1.0, 1.0], decimal=5)
    np.testing.assert_array_almost_equal(jnp.imag(result_jax), [0.0, 0.0, 0.0], decimal=5)


def test_jax_evaluator_autograd_gradients() -> None:
    # EML tree with constants: c0 * x - ln(c1) => eml(c0 * x, c1)
    tree = EMLNode(
        EMLNode(ConstantLeaf(2.0), VariableLeaf("x")), # left: exp(c0 * x)
        ConstantLeaf(3.0), # right: log(c1)
    )

    # f(x) = exp(c0 * x) - log(c1)
    # df/dc0 = x * exp(c0 * x)
    # df/dc1 = -1/c1

    inputs_jax = {"x": jnp.array([1.5])}

    def objective(params: jnp.ndarray) -> jnp.ndarray:
        # returns the prediction at x=1.5
        preds = evaluate_expression_jax(tree, inputs_jax, params, use_clipping=True)
        return preds[0]

    val_and_grad_fn = jax.value_and_grad(objective)

    c0 = 2.0
    c1 = 3.0
    val, grads = val_and_grad_fn(jnp.array([c0, c1]))

    x_val = 1.5
    expected_val = np.exp(np.exp(c0) - np.log(x_val)) - np.log(c1)
    expected_dc0 = np.exp(c0) * np.exp(np.exp(c0) - np.log(x_val))
    expected_dc1 = -1.0 / c1

    assert np.allclose(val, expected_val)
    assert np.allclose(grads[0], expected_dc0)
    assert np.allclose(grads[1], expected_dc1)
