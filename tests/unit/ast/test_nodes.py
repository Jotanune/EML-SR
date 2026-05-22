"""Unit tests for the EML expression tree."""

from __future__ import annotations

import pytest

from eml_sr.ast import ConstantOne, ConstantLeaf, EMLNode, VariableLeaf


def test_terminal_leaves_expose_expected_metadata() -> None:
    variable = VariableLeaf("x")
    constant = ConstantOne()
    const_leaf = ConstantLeaf(3.5)

    assert variable.serialize() == "var:x"
    assert variable.depth() == 0
    assert variable.variables() == ("x",)

    assert constant.serialize() == "1"
    assert constant.depth() == 0
    assert constant.variables() == ()

    assert const_leaf.serialize() == "const:3.5"
    assert const_leaf.depth() == 0
    assert const_leaf.variables() == ()
    assert isinstance(const_leaf.value, float)



def test_eml_node_serialization_is_deterministic() -> None:
    left = EMLNode(VariableLeaf("x"), VariableLeaf("y"))
    right = ConstantOne()

    node_a = EMLNode(left, right)
    node_b = EMLNode(left, right)

    assert node_a.serialize() == "eml(eml(var:x,var:y),1)"
    assert node_a.serialize() == node_b.serialize()


def test_eml_node_tracks_depth_and_unique_variables() -> None:
    node = EMLNode(
        EMLNode(VariableLeaf("z"), ConstantOne()),
        EMLNode(VariableLeaf("x"), VariableLeaf("z")),
    )

    assert node.depth() == 2
    assert node.variables() == ("x", "z")


def test_variable_leaf_requires_a_name() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        VariableLeaf("")
