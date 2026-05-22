"""Tests for translating EML trees back into readable symbolic form."""

from __future__ import annotations

from sympy import Symbol

from eml_sr.ast import ConstantOne, EMLNode, VariableLeaf
from eml_sr.compiler import CompiledExpression, compile_tree


def test_compile_terminal_leaves() -> None:
    variable = compile_tree(VariableLeaf("x"))
    constant = compile_tree(ConstantOne())

    assert isinstance(variable, CompiledExpression)
    assert variable.tree_serialization == "var:x"
    assert variable.variables == ("x",)
    assert variable.human_readable == "x"
    assert variable.sympy_expression == Symbol("x")

    assert constant.tree_serialization == "1"
    assert constant.variables == ()
    assert constant.human_readable == "1"


def test_compile_eml_tree_to_sympy_expression() -> None:
    compiled = compile_tree(EMLNode(VariableLeaf("x"), VariableLeaf("y")))

    assert compiled.tree_serialization == "eml(var:x,var:y)"
    assert compiled.variables == ("x", "y")
    assert compiled.human_readable == "exp(x) - log(y)"
    assert str(compiled.sympy_expression) == "exp(x) - log(y)"


def test_compile_nested_tree_preserves_structure() -> None:
    tree = EMLNode(
        EMLNode(VariableLeaf("x"), ConstantOne()),
        EMLNode(VariableLeaf("y"), VariableLeaf("x")),
    )

    compiled = compile_tree(tree)

    assert compiled.tree_serialization == "eml(eml(var:x,1),eml(var:y,var:x))"
    assert compiled.variables == ("x", "y")
    assert "exp(exp(x) - log(1))" in compiled.human_readable
    assert "log(exp(y) - log(x))" in compiled.human_readable


def test_compile_tree_with_simplify() -> None:
    tree = EMLNode(VariableLeaf("x"), ConstantOne())
    compiled_raw = compile_tree(tree, simplify=False)
    compiled_simplified = compile_tree(tree, simplify=True)

    assert compiled_raw.human_readable == "exp(x) - log(1)"
    assert compiled_simplified.human_readable == "exp(x)"
