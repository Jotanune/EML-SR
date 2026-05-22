"""JAX-vectorized EML evaluation for batch population scoring and autograd.

This module provides a JAX-compatible alternative to the NumPy evaluator. It operates
on JAX arrays, enabling JIT-compiled batch evaluations and automatic differentiation (autograd).
"""

from __future__ import annotations

from typing import Mapping
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from eml_sr.ast import ConstantOne, ConstantLeaf, EMLNode, Expression, VariableLeaf


def evaluate_expression_jax(
    tree: Expression,
    inputs: Mapping[str, jnp.ndarray],
    params: jnp.ndarray,
    output_limit: float = 1e20,
    exp_input_limit: float = 50.0,
    positive_limit: float = 1e20,
    use_clipping: bool = True,
) -> jnp.ndarray:
    """Evaluate an EML expression tree over N samples simultaneously using JAX.

    Parameters
    ----------
    tree:
        Any ``Expression`` node (``VariableLeaf``, ``ConstantOne``, or ``EMLNode``).
    inputs:
        Mapping from variable name to a 1-D JAX array of length N. All arrays
        must have the same shape.
    params:
        1-D JAX array of constant values to inject into the ConstantLeaf nodes.
    output_limit, exp_input_limit, positive_limit:
        Soft-clipping limits identical to SoftClippingStrategy parameters.
    use_clipping:
        If True, applies soft-clipping and positive projection. Set False for
        unclipped ComplexDomainStrategy evaluation.

    Returns
    -------
    jnp.ndarray
        1-D JAX array of length N with the stabilized evaluation result for each sample.
    """
    idx_ref = [0]

    def _eval(node: Expression) -> jnp.ndarray:
        if isinstance(node, VariableLeaf):
            return inputs[node.name]

        if isinstance(node, ConstantOne):
            first_input = next(iter(inputs.values()))
            return jnp.ones_like(first_input)

        if isinstance(node, ConstantLeaf):
            if isinstance(node.value, complex):
                first_input = next(iter(inputs.values()))
                return jnp.full_like(first_input, node.value, dtype=complex)
            val = params[idx_ref[0]]
            idx_ref[0] += 1
            first_input = next(iter(inputs.values()))
            return jnp.full_like(first_input, val)

        assert isinstance(node, EMLNode)

        left_vals = _eval(node.left)
        right_vals = _eval(node.right)

        if use_clipping:
            safe_x = jnp.clip(left_vals, -exp_input_limit, exp_input_limit)
            safe_y = jnp.clip(right_vals, 1e-300, positive_limit)
            raw = jnp.exp(safe_x) - jnp.log(safe_y)
            return jnp.clip(raw, -output_limit, output_limit)
        else:
            return jnp.exp(left_vals) - jnp.log(right_vals)

    return _eval(tree)


__all__ = ["evaluate_expression_jax"]
