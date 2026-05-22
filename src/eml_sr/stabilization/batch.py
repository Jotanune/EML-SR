"""NumPy-vectorized EML evaluation for batch population scoring.

This module provides a vectorized alternative to the scalar ``evaluate_expression``
function.  Instead of evaluating a tree for each sample individually, it operates
on NumPy arrays so that an entire dataset is processed in a single recursive pass
using C-level array operations.

Only the ``SoftClipping`` stabilization policy is implemented here because it is
the best-performing strategy and maps cleanly to element-wise NumPy primitives.
All other strategies retain their original scalar code paths.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

from eml_sr.ast import ConstantOne, ConstantLeaf, EMLNode, Expression, VariableLeaf


def _soft_clip_np(arr: np.ndarray, limit: float) -> np.ndarray:
    """Element-wise hard clip, matching the scalar ``_soft_clip`` helper."""
    return np.clip(arr, -limit, limit)


def _project_positive_np(arr: np.ndarray, limit: float, epsilon: float = 1e-300) -> np.ndarray:
    """Element-wise positive projection, matching the scalar ``_project_positive`` helper."""
    return np.clip(arr, epsilon, limit)


def evaluate_expression_numpy(
    tree: Expression,
    inputs: Mapping[str, np.ndarray],
    output_limit: float = 1e20,
    exp_input_limit: float = 50.0,
    positive_limit: float = 1e20,
) -> np.ndarray:
    """Evaluate an EML expression tree over N samples simultaneously.

    Parameters
    ----------
    tree:
        Any ``Expression`` node (``VariableLeaf``, ``ConstantOne``, or ``EMLNode``).
    inputs:
        Mapping from variable name to a 1-D NumPy array of length N.  All arrays
        must have the same shape.
    output_limit, exp_input_limit, positive_limit:
        Soft-clipping limits identical to ``SoftClippingStrategy`` parameters.

    Returns
    -------
    np.ndarray
        1-D array of length N with the stabilized evaluation result for each sample.
    """
    if isinstance(tree, VariableLeaf):
        return inputs[tree.name].copy()

    if isinstance(tree, ConstantOne):
        n = next(iter(inputs.values())).shape[0]
        return np.ones(n, dtype=float)

    if isinstance(tree, ConstantLeaf):
        n = next(iter(inputs.values())).shape[0]
        val = tree.value.real if isinstance(tree.value, complex) else tree.value
        return np.full(n, float(val), dtype=float)

    assert isinstance(tree, EMLNode)

    left_vals = evaluate_expression_numpy(tree.left, inputs, output_limit, exp_input_limit, positive_limit)
    right_vals = evaluate_expression_numpy(tree.right, inputs, output_limit, exp_input_limit, positive_limit)

    safe_x = _soft_clip_np(left_vals, exp_input_limit)
    safe_y = _project_positive_np(right_vals, positive_limit)
    raw = np.exp(safe_x) - np.log(safe_y)
    return _soft_clip_np(raw, output_limit)


__all__ = ["evaluate_expression_numpy"]
