"""Core EML expression tree nodes."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


class Expression(ABC):
    """Common protocol for any EML expression tree node."""

    @abstractmethod
    def serialize(self) -> str:
        """Return a deterministic structural representation."""

    @abstractmethod
    def depth(self) -> int:
        """Return the maximum operator depth beneath this node."""

    @abstractmethod
    def variables(self) -> tuple[str, ...]:
        """Return the sorted unique variable names used by this node."""

    def __str__(self) -> str:
        return self.serialize()


@dataclass(frozen=True, slots=True)
class VariableLeaf(Expression):
    """Terminal node that points to an input variable."""

    name: str

    def __post_init__(self) -> None:
        normalized_name = self.name.strip()
        if not normalized_name:
            raise ValueError("VariableLeaf name must be non-empty.")

        object.__setattr__(self, "name", normalized_name)

    def serialize(self) -> str:
        return f"var:{self.name}"

    def depth(self) -> int:
        return 0

    def variables(self) -> tuple[str, ...]:
        return (self.name,)


@dataclass(frozen=True, slots=True)
class ConstantOne(Expression):
    """Terminal node for the only allowed scalar constant."""

    def serialize(self) -> str:
        return "1"

    def depth(self) -> int:
        return 0

    def variables(self) -> tuple[str, ...]:
        return ()


@dataclass(frozen=True, slots=True)
class ConstantLeaf(Expression):
    """Terminal node for an arbitrary scalar constant (real or complex)."""

    value: float | complex

    def __post_init__(self) -> None:
        # Coerce to float when purely real, so real-domain strategies see a plain float.
        v = self.value
        if isinstance(v, complex) and v.imag == 0.0:
            object.__setattr__(self, "value", float(v.real))
        elif not isinstance(v, (int, float, complex)):
            object.__setattr__(self, "value", float(v))

    def serialize(self) -> str:
        v = self.value
        if isinstance(v, complex):
            return f"const:{v.real:g}+{v.imag:g}j"
        return f"const:{v}"

    def depth(self) -> int:
        return 0

    def variables(self) -> tuple[str, ...]:
        return ()


@dataclass(frozen=True, slots=True)
class EMLNode(Expression):
    """Binary node that applies the `eml(x, y)` operator to two children."""

    left: Expression
    right: Expression

    def serialize(self) -> str:
        return f"eml({self.left.serialize()},{self.right.serialize()})"

    def depth(self) -> int:
        return 1 + max(self.left.depth(), self.right.depth())

    def variables(self) -> tuple[str, ...]:
        names = set(self.left.variables())
        names.update(self.right.variables())
        return tuple(sorted(names))


__all__ = ["ConstantOne", "ConstantLeaf", "EMLNode", "Expression", "VariableLeaf"]
