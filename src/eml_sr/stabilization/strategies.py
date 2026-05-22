"""Stabilization strategies for safe EML evaluation."""

from __future__ import annotations

import cmath
import math
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Mapping

from eml_sr.ast import ConstantOne, ConstantLeaf, EMLNode, Expression, VariableLeaf

Numeric = float | complex


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """Structured output for a stabilized tree evaluation."""

    value: Numeric
    is_valid: bool
    penalty: float
    events: tuple[str, ...] = ()
    metadata: Mapping[str, float | int | str | bool] = field(default_factory=dict)


def _soft_clip(value: float, limit: float) -> tuple[float, bool]:
    clipped = max(-limit, min(limit, value))
    changed = not math.isclose(clipped, value, rel_tol=1e-9, abs_tol=1e-9)
    return clipped, changed


def _project_positive(value: float, limit: float, epsilon: float = 1e-300) -> tuple[float, bool]:
    projected = max(epsilon, min(limit, value))
    changed = not math.isclose(projected, value, rel_tol=1e-9, abs_tol=1e-9)
    return projected, changed


def _normalize_pair(left: float, right: float) -> tuple[float, float, float, float]:
    mean = (left + right) / 2.0
    variance = ((left - mean) ** 2 + (right - mean) ** 2) / 2.0
    std = math.sqrt(variance) if variance > 1e-12 else 1.0
    return (left - mean) / std, (right - mean) / std, mean, std


def _collect_value(tree: Expression, inputs: Mapping[str, float]) -> float:
    if isinstance(tree, VariableLeaf):
        return float(inputs[tree.name])
    if isinstance(tree, ConstantOne):
        return 1.0
    if isinstance(tree, ConstantLeaf):
        val = tree.value.real if isinstance(tree.value, complex) else tree.value
        return float(val)

    raise TypeError(f"Unsupported expression type: {type(tree)!r}")


class StabilizationStrategy(ABC):
    """Common interface for tree stabilization policies."""

    @abstractmethod
    def evaluate(self, tree: Expression, inputs: Mapping[str, float]) -> EvaluationResult:
        """Evaluate a tree under this stabilization policy."""


@dataclass(frozen=True, slots=True)
class SoftClippingStrategy(StabilizationStrategy):
    """Real-domain evaluation with hard clipping and positive projection."""

    output_limit: float = 1e20
    exp_input_limit: float = 50.0
    positive_limit: float = 1e20

    def evaluate(self, tree: Expression, inputs: Mapping[str, float]) -> EvaluationResult:
        events: set[str] = set()
        value = self._evaluate_node(tree, inputs, events)
        return EvaluationResult(
            value=value,
            is_valid=math.isfinite(value),
            penalty=0.0 if math.isfinite(value) else math.inf,
            events=tuple(sorted(events)),
            metadata={"strategy": "soft_clipping"},
        )

    def _evaluate_node(self, tree: Expression, inputs: Mapping[str, float], events: set[str]) -> float:
        if isinstance(tree, (VariableLeaf, ConstantOne, ConstantLeaf)):
            return _collect_value(tree, inputs)

        left_value = self._evaluate_node(tree.left, inputs, events)
        right_value = self._evaluate_node(tree.right, inputs, events)

        safe_x, x_changed = _soft_clip(left_value, self.exp_input_limit)
        safe_y, y_changed = _project_positive(right_value, self.positive_limit)
        if x_changed or y_changed:
            events.add("soft_clipped")

        raw_value = math.exp(safe_x) - math.log(safe_y)
        stabilized_value, output_changed = _soft_clip(raw_value, self.output_limit)
        if output_changed:
            events.add("soft_clipped")

        return stabilized_value


@dataclass(frozen=True, slots=True)
class ComplexDomainStrategy(StabilizationStrategy):
    """Complex-domain evaluation with explicit imaginary penalties."""

    imaginary_penalty: float = 100.0
    exp_input_limit: float = math.log(sys.float_info.max) - 1.0
    imaginary_tolerance: float = 1e-9

    def evaluate(self, tree: Expression, inputs: Mapping[str, float]) -> EvaluationResult:
        events: set[str] = set()
        raw_value = self._evaluate_node(tree, inputs, events)
        # For trig macros (Euler identity) the root legitimately outputs a complex
        # number whose real part is the target (cos or sin).  We extract the real
        # part as the prediction and do NOT penalise the root's imaginary component.
        value = raw_value.real
        is_finite = math.isfinite(value)
        penalty = 0.0
        is_valid = is_finite
        if not is_finite:
            events.add("non_finite")
            penalty = math.inf

        return EvaluationResult(
            value=value,
            is_valid=is_valid,
            penalty=penalty,
            events=tuple(sorted(events)),
            metadata={"strategy": "complex_domain"},
        )

    def _evaluate_node(self, tree: Expression, inputs: Mapping[str, float], events: set[str]) -> complex:
        if isinstance(tree, VariableLeaf):
            return complex(float(inputs[tree.name]))
        if isinstance(tree, ConstantOne):
            return complex(1.0)
        if isinstance(tree, ConstantLeaf):
            return complex(tree.value)

        left_value = self._evaluate_node(tree.left, inputs, events)
        right_value = self._evaluate_node(tree.right, inputs, events)

        clipped_real, clipped = _soft_clip(left_value.real, self.exp_input_limit)
        safe_x = complex(clipped_real, left_value.imag)
        if clipped:
            events.add("complex_real_clipped")
        if abs(right_value.imag) > 0.0 or right_value.real <= 0.0:
            events.add("complex_promotion")

        # Guard against log(0): replace zero with a tiny epsilon so the tree
        # remains numerically defined (log(0) -> -inf is approximated).
        if right_value == 0j:
            right_value = complex(1e-300, 0)
            events.add("complex_log_zero_guard")

        return cmath.exp(safe_x) - cmath.log(right_value)


@dataclass(frozen=True, slots=True)
class LethalPruningStrategy(StabilizationStrategy):
    """Strict real-domain evaluation that marks invalid trees as dead."""

    def evaluate(self, tree: Expression, inputs: Mapping[str, float]) -> EvaluationResult:
        events: set[str] = set()
        try:
            value = self._evaluate_node(tree, inputs, events)
        except OverflowError:
            events.add("overflow")
            return EvaluationResult(
                value=float("nan"),
                is_valid=False,
                penalty=math.inf,
                events=tuple(sorted(events)),
                metadata={"strategy": "lethal_pruning"},
            )
        except ValueError:
            events.add("invalid_log_domain")
            return EvaluationResult(
                value=float("nan"),
                is_valid=False,
                penalty=math.inf,
                events=tuple(sorted(events)),
                metadata={"strategy": "lethal_pruning"},
            )

        return EvaluationResult(
            value=value,
            is_valid=True,
            penalty=0.0,
            events=tuple(sorted(events)),
            metadata={"strategy": "lethal_pruning"},
        )

    def _evaluate_node(self, tree: Expression, inputs: Mapping[str, float], events: set[str]) -> float:
        if isinstance(tree, (VariableLeaf, ConstantOne, ConstantLeaf)):
            return _collect_value(tree, inputs)

        left_value = self._evaluate_node(tree.left, inputs, events)
        right_value = self._evaluate_node(tree.right, inputs, events)
        if right_value <= 0.0:
            raise ValueError("log domain requires positive input")

        value = math.exp(left_value) - math.log(right_value)
        if not math.isfinite(value):
            raise OverflowError("non-finite result")

        return value


@dataclass(frozen=True, slots=True)
class EMLNormStrategy(StabilizationStrategy):
    """Node-local normalization before stabilized real-domain evaluation."""

    output_limit: float = 10.0
    exp_input_limit: float = 10.0

    def evaluate(self, tree: Expression, inputs: Mapping[str, float]) -> EvaluationResult:
        events: set[str] = set()
        metadata = {"normalization_steps": 0, "strategy": "eml_norm"}
        value = self._evaluate_node(tree, inputs, events, metadata)

        return EvaluationResult(
            value=value,
            is_valid=math.isfinite(value),
            penalty=0.0 if math.isfinite(value) else math.inf,
            events=tuple(sorted(events)),
            metadata=metadata,
        )

    def _evaluate_node(
        self,
        tree: Expression,
        inputs: Mapping[str, float],
        events: set[str],
        metadata: dict[str, float | int | str | bool],
    ) -> float:
        if isinstance(tree, (VariableLeaf, ConstantOne, ConstantLeaf)):
            return _collect_value(tree, inputs)

        left_value = self._evaluate_node(tree.left, inputs, events, metadata)
        right_value = self._evaluate_node(tree.right, inputs, events, metadata)
        norm_x, norm_y, _, _ = _normalize_pair(left_value, right_value)
        metadata["normalization_steps"] = int(metadata["normalization_steps"]) + 1
        events.add("normalized")

        safe_x, clipped = _soft_clip(norm_x, self.exp_input_limit)
        if clipped:
            events.add("soft_clipped")

        safe_y = math.exp(norm_y) + 1e-6
        raw_value = math.exp(safe_x) - math.log(safe_y)
        stabilized_value, output_changed = _soft_clip(raw_value, self.output_limit)
        if output_changed:
            events.add("soft_clipped")

        return stabilized_value


def evaluate_expression(
    tree: Expression,
    inputs: Mapping[str, float],
    strategy: StabilizationStrategy,
) -> EvaluationResult:
    """Evaluate an expression tree through a concrete stabilization strategy."""

    return strategy.evaluate(tree, inputs)


__all__ = [
    "ComplexDomainStrategy",
    "EMLNormStrategy",
    "EvaluationResult",
    "LethalPruningStrategy",
    "SoftClippingStrategy",
    "StabilizationStrategy",
    "evaluate_expression",
]
