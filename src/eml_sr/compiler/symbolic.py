"""Inverse compilation from EML trees into readable symbolic expressions."""

from __future__ import annotations

import math
from dataclasses import dataclass

from sympy import Add, Expr, Float, Integer, Mul, Symbol, exp, log

from eml_sr.ast import ConstantOne, EMLNode, Expression, VariableLeaf


@dataclass(frozen=True, slots=True)
class CompiledExpression:
    """Readable symbolic representation of an EML tree."""

    tree_serialization: str
    sympy_expression: Expr
    human_readable: str
    variables: tuple[str, ...]


def compile_tree(
    tree: Expression,
    scale: float = 1.0,
    bias: float = 0.0,
) -> CompiledExpression:
    """Compile an EML tree into a SymPy expression plus readable metadata."""

    sympy_expression = _compile_node(tree)
    normalized_scale = _normalize_scalar(scale)
    normalized_bias = _normalize_scalar(bias)

    if normalized_scale == 0.0:
        sympy_expression = _compile_scalar(normalized_bias)
    else:
        if normalized_scale != 1.0:
            sympy_expression = Mul(_compile_scalar(normalized_scale), sympy_expression, evaluate=False)
        if normalized_bias != 0.0:
            sympy_expression = Add(sympy_expression, _compile_scalar(normalized_bias), evaluate=False)

    return CompiledExpression(
        tree_serialization=tree.serialize(),
        sympy_expression=sympy_expression,
        human_readable=str(sympy_expression),
        variables=tree.variables(),
    )


def _compile_node(tree: Expression) -> Expr:
    if isinstance(tree, VariableLeaf):
        return Symbol(tree.name)
    if isinstance(tree, ConstantOne):
        return Integer(1)
    if isinstance(tree, EMLNode):
        left_expression = exp(_compile_node(tree.left), evaluate=False)
        right_expression = log(_compile_node(tree.right), evaluate=False)
        return Add(left_expression, Mul(-1, right_expression, evaluate=False), evaluate=False)

    raise TypeError(f"Unsupported expression type: {type(tree)!r}")


def _normalize_scalar(value: float, tolerance: float = 1e-12) -> float:
    if math.isclose(value, round(value), abs_tol=tolerance):
        return float(round(value))

    return float(value)


def _compile_scalar(value: float) -> Expr:
    if float(value).is_integer():
        return Integer(int(value))

    return Float(value)


__all__ = ["CompiledExpression", "compile_tree"]
