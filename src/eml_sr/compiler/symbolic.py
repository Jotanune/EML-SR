"""Inverse compilation from EML trees into readable symbolic expressions."""

from __future__ import annotations

import math
from dataclasses import dataclass

from sympy import Add, Expr, Float, I, Integer, Mul, Symbol, exp, log

from eml_sr.ast import ConstantOne, ConstantLeaf, EMLNode, Expression, VariableLeaf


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
    simplify: bool = False,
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

    if simplify:
        sympy_expression = simplify_sympy_expression(sympy_expression)

    return CompiledExpression(
        tree_serialization=tree.serialize(),
        sympy_expression=sympy_expression,
        human_readable=str(sympy_expression),
        variables=tree.variables(),
    )


def simplify_sympy_expression(expr: Expr) -> Expr:
    """Perform constant folding, float cleaning, and algebraic simplification on a SymPy expression."""
    import sympy as sp

    # 1. Recursive constant folding to avoid NaN/zoo from intermediate EML identity loops
    def fold_constants(node):
        if not node.free_symbols:
            try:
                val = complex(node.evalf())
                if abs(val.imag) < 1e-12:
                    return sp.Float(val.real)
                return sp.Float(val.real) + sp.I * sp.Float(val.imag)
            except Exception:
                pass
        if node.args:
            return node.func(*[fold_constants(arg) for arg in node.args], evaluate=False)
        return node

    # 2. Clean floats to integers (e.g. 1.0 -> 1) so SymPy can cancel/simplify exponents
    def clean_floats(node):
        if isinstance(node, sp.Float):
            val = float(node)
            if abs(val - round(val)) < 1e-9:
                return sp.Integer(int(round(val)))
            return node
        if node.args:
            return node.func(*[clean_floats(arg) for arg in node.args], evaluate=False)
        return node

    # Fold constants first
    expr = fold_constants(expr)
    # Clean floats before simplification
    expr = clean_floats(expr)

    # 3. Replace all free variables with positive variables so SymPy can simplify EML log/exp branch cuts
    original_symbols = list(expr.free_symbols)
    positive_subs = {}
    for sym in original_symbols:
        if not sym.is_positive:
            positive_subs[sym] = sp.Symbol(sym.name, positive=True)
    if positive_subs:
        expr = expr.subs(positive_subs)

    # Simplify complex form using SymPy
    expr = sp.simplify(expr)

    # If the expression contains complex numbers (has I), take the real part and simplify again
    if expr.has(sp.I):
        expr = sp.re(expr)
        expr = sp.simplify(expr)

    # Clean floats again after simplification to catch any newly generated Float exponents/coefficients
    expr = clean_floats(expr)

    # Restore the original symbols (reversing the positive assumptions)
    if positive_subs:
        inv_subs = {v: k for k, v in positive_subs.items()}
        expr = expr.subs(inv_subs)

    return expr


def _compile_node(tree: Expression) -> Expr:
    if isinstance(tree, VariableLeaf):
        return Symbol(tree.name)
    if isinstance(tree, ConstantOne):
        return Integer(1)
    if isinstance(tree, ConstantLeaf):
        v = tree.value
        if isinstance(v, complex):
            real_part = _compile_scalar(v.real)
            if v.imag == 0.0:
                return real_part
            imag_part = Mul(I, _compile_scalar(v.imag), evaluate=False)
            return Add(real_part, imag_part, evaluate=False)
        return _compile_scalar(v)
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


__all__ = ["CompiledExpression", "compile_tree", "simplify_sympy_expression"]
