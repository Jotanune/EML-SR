"""Inverse compilation from EML trees into readable symbolic expressions."""

from __future__ import annotations

from dataclasses import dataclass

from sympy import Add, Expr, Integer, Mul, Symbol, exp, log

from eml_sr.ast import ConstantOne, EMLNode, Expression, VariableLeaf


@dataclass(frozen=True, slots=True)
class CompiledExpression:
    """Readable symbolic representation of an EML tree."""

    tree_serialization: str
    sympy_expression: Expr
    human_readable: str
    variables: tuple[str, ...]


def compile_tree(tree: Expression) -> CompiledExpression:
    """Compile an EML tree into a SymPy expression plus readable metadata."""

    sympy_expression = _compile_node(tree)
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


__all__ = ["CompiledExpression", "compile_tree"]
