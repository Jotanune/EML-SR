"""Physical dimensions loading, macro pattern matching, and unit propagation."""

from __future__ import annotations

import csv
import math
from pathlib import Path
import numpy as np

from eml_sr.ast import ConstantOne, ConstantLeaf, EMLNode, Expression, VariableLeaf


# ---------------------------------------------------------------------------
# Catalogs and Units Loader
# ---------------------------------------------------------------------------

def load_feynman_units(catalogs_dir: str | Path) -> dict[str, np.ndarray]:
    """Load variable physical dimensions from catalogs/units.csv.

    Returns a dictionary mapping variable names to their 5-element SI dimension vector:
    [Length (m), Time (s), Mass (kg), Temperature (T), Voltage (V)].
    """
    catalogs_path = Path(catalogs_dir)
    units_file = catalogs_path / "units.csv"
    if not units_file.exists():
        raise FileNotFoundError(f"Units catalog not found at {units_file.resolve()}")

    units_dict: dict[str, np.ndarray] = {}
    with open(units_file, mode="r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            var_name = row.get("Variable")
            if not var_name:
                continue
            try:
                m = float(row.get("m", 0.0))
                s = float(row.get("s", 0.0))
                kg = float(row.get("kg", 0.0))
                T = float(row.get("T", 0.0))
                V = float(row.get("V", 0.0))
                units_dict[var_name.strip()] = np.array([m, s, kg, T, V], dtype=float)
            except (ValueError, TypeError):
                continue

    return units_dict


def load_case_output_dimensions(catalogs_dir: str | Path, units_dict: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Map Feynman/Bonus equation filenames (case names) to their target output dimensions.

    Uses units_dict to resolve variable dimensions.
    """
    catalogs_path = Path(catalogs_dir)
    case_dims: dict[str, np.ndarray] = {}

    for csv_name in ["FeynmanEquations.csv", "BonusEquations.csv"]:
        eq_file = catalogs_path / csv_name
        if not eq_file.exists():
            continue

        with open(eq_file, mode="r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                case_name = row.get("Filename")
                output_var = row.get("Output")
                if not case_name or not output_var:
                    continue

                case_name = case_name.strip()
                output_var = output_var.strip()

                if output_var in units_dict:
                    case_dims[case_name] = units_dict[output_var]
                else:
                    # Default to dimensionless if output is not in units mapping
                    case_dims[case_name] = np.zeros(5, dtype=float)

    return case_dims


# ---------------------------------------------------------------------------
# EML AST Subtree Pattern Matchers for Physical Macros
# ---------------------------------------------------------------------------

def is_exp(node: Expression) -> tuple[bool, Expression | None]:
    """Matches: EMLNode(x, ConstantOne) equivalent to e^x."""
    if isinstance(node, EMLNode) and (
        isinstance(node.right, ConstantOne) or
        (isinstance(node.right, ConstantLeaf) and node.right.value == 1.0)
    ):
        return True, node.left
    return False, None


def is_log(node: Expression) -> tuple[bool, Expression | None]:
    """Matches EMLNode(ConstantOne, EMLNode(EMLNode(ConstantOne, z), ConstantOne)) equivalent to ln(z)."""
    if not isinstance(node, EMLNode):
        return False, None
    left_ok = isinstance(node.left, ConstantOne) or (isinstance(node.left, ConstantLeaf) and node.left.value == 1.0)
    if not left_ok:
        return False, None
    right_ok, w = is_exp(node.right)
    if right_ok and isinstance(w, EMLNode):
        w_left_ok = isinstance(w.left, ConstantOne) or (isinstance(w.left, ConstantLeaf) and w.left.value == 1.0)
        if w_left_ok:
            return True, w.right
    return False, None


def is_zero(node: Expression) -> bool:
    """Matches _eml_zero() equivalent to ln(1) = 0."""
    matched, z = is_log(node)
    return matched and (isinstance(z, ConstantOne) or (isinstance(z, ConstantLeaf) and z.value == 1.0))


def is_sub(node: Expression) -> tuple[bool, Expression | None, Expression | None]:
    """Matches EMLNode(_eml_log(a), _eml_exp(b)) equivalent to a - b."""
    if isinstance(node, EMLNode):
        matched_l, a = is_log(node.left)
        matched_r, b = is_exp(node.right)
        if matched_l and matched_r:
            return True, a, b
    return False, None, None


def is_neg(node: Expression) -> tuple[bool, Expression | None]:
    """Matches _eml_sub(_eml_zero(), z) equivalent to -z."""
    matched, a, b = is_sub(node)
    if matched and is_zero(a):
        return True, b
    return False, None


def is_add(node: Expression) -> tuple[bool, Expression | None, Expression | None]:
    """Matches _eml_sub(a, _eml_neg(b)) equivalent to a + b."""
    matched, a, b_neg = is_sub(node)
    if matched:
        matched_neg, b = is_neg(b_neg)
        if matched_neg:
            return True, a, b
    return False, None, None


def is_product(node: Expression) -> tuple[bool, Expression | None, Expression | None]:
    """Matches _eml_exp(_eml_add(_eml_log(a), _eml_log(b))) equivalent to a * b."""
    matched_exp, w = is_exp(node)
    if matched_exp:
        matched_add, log_a, log_b = is_add(w)
        if matched_add:
            matched_log_a, a = is_log(log_a)
            matched_log_b, b = is_log(log_b)
            if matched_log_a and matched_log_b:
                return True, a, b
    return False, None, None


def is_division(node: Expression) -> tuple[bool, Expression | None, Expression | None]:
    """Matches _eml_exp(EMLNode(_eml_log(_eml_log(num)), denom)) equivalent to num / denom."""
    matched_exp, w = is_exp(node)
    if matched_exp and isinstance(w, EMLNode):
        matched_log_log, log_num = is_log(w.left)
        if matched_log_log:
            matched_log, num = is_log(log_num)
            if matched_log:
                return True, num, w.right
    return False, None, None


def is_inv(node: Expression) -> tuple[bool, Expression | None]:
    """Matches _eml_exp(_eml_neg(_eml_log(z))) equivalent to 1/z."""
    matched_exp, w = is_exp(node)
    if matched_exp:
        matched_neg, log_z = is_neg(w)
        if matched_neg:
            matched_log, z = is_log(log_z)
            if matched_log:
                return True, z
    return False, None


def is_cosine(node: Expression) -> tuple[bool, Expression | None]:
    """Matches _eml_exp(build_product_macro(ConstantLeaf(1j), arg)) equivalent to cos(arg)."""
    matched_exp, w = is_exp(node)
    if matched_exp:
        matched_prod, const, arg = is_product(w)
        if matched_prod and isinstance(const, ConstantLeaf) and const.value == 1j:
            return True, arg
    return False, None


def is_sine(node: Expression) -> tuple[bool, Expression | None]:
    """Matches build_product_macro(ConstantLeaf(-1j), build_cosine_macro(arg)) equivalent to sin(arg)."""
    matched_prod, const, cos_node = is_product(node)
    if matched_prod and isinstance(const, ConstantLeaf) and const.value == -1j:
        matched_cos, arg = is_cosine(cos_node)
        if matched_cos:
            return True, arg
    return False, None


def is_power(node: Expression) -> tuple[bool, Expression | None, float | None]:
    """Matches _eml_exp(build_product_macro(ConstantLeaf(k), _eml_log(base))) equivalent to base^k."""
    matched_exp, w = is_exp(node)
    if matched_exp:
        matched_prod, const, log_base = is_product(w)
        if matched_prod and isinstance(const, ConstantLeaf) and not isinstance(const.value, complex):
            matched_log, base = is_log(log_base)
            if matched_log:
                return True, base, float(const.value)
    return False, None, None


# ---------------------------------------------------------------------------
# Recursive Dimensional Propagator
# ---------------------------------------------------------------------------

def is_constant_subtree(node: Expression) -> bool:
    """Check if a node has no VariableLeaf descendants (is a pure constant wildcard subtree)."""
    if isinstance(node, VariableLeaf):
        return False
    if isinstance(node, (ConstantOne, ConstantLeaf)):
        return True
    if isinstance(node, EMLNode):
        return is_constant_subtree(node.left) and is_constant_subtree(node.right)
    return False


def _propagate_dims_soft(node: Expression, var_dims: dict[str, np.ndarray]) -> tuple[np.ndarray, bool, int, str]:
    """Soft propagation of physical dimensions, returning (dimension_vector, is_wildcard, error_count, error_msg)."""
    if is_constant_subtree(node):
        return np.zeros(5, dtype=float), True, 0, ""

    if isinstance(node, VariableLeaf):
        if node.name not in var_dims:
            # Default to dimensionless if missing
            return np.zeros(5, dtype=float), False, 0, ""
        return var_dims[node.name], False, 0, ""

    # 1. Sine / Cosine macros
    matched_sin, arg = is_sine(node)
    if matched_sin and arg is not None:
        dim_arg, wild_arg, err_arg, msg_arg = _propagate_dims_soft(arg, var_dims)
        err = err_arg
        msg = msg_arg
        if not wild_arg and not np.allclose(dim_arg, 0.0):
            err += 1
            if not msg:
                msg = "Sine argument must be dimensionless"
        return np.zeros(5, dtype=float), False, err, msg

    matched_cos, arg = is_cosine(node)
    if matched_cos and arg is not None:
        dim_arg, wild_arg, err_arg, msg_arg = _propagate_dims_soft(arg, var_dims)
        err = err_arg
        msg = msg_arg
        if not wild_arg and not np.allclose(dim_arg, 0.0):
            err += 1
            if not msg:
                msg = "Sine argument must be dimensionless"
        return np.zeros(5, dtype=float), False, err, msg

    # 2. Power macro
    matched_pow, base, exponent = is_power(node)
    if matched_pow and base is not None and exponent is not None:
        dim_base, wild_base, err_base, msg_base = _propagate_dims_soft(base, var_dims)
        if wild_base:
            return np.zeros(5, dtype=float), True, err_base, msg_base
        return exponent * dim_base, False, err_base, msg_base

    # 3. Product / Division / Inversion macros
    matched_inv, z = is_inv(node)
    if matched_inv and z is not None:
        dim_z, wild_z, err_z, msg_z = _propagate_dims_soft(z, var_dims)
        if wild_z:
            return np.zeros(5, dtype=float), True, err_z, msg_z
        return -dim_z, False, err_z, msg_z

    matched_prod, a, b = is_product(node)
    if matched_prod and a is not None and b is not None:
        dim_a, wild_a, err_a, msg_a = _propagate_dims_soft(a, var_dims)
        dim_b, wild_b, err_b, msg_b = _propagate_dims_soft(b, var_dims)
        err = err_a + err_b
        msg = msg_a or msg_b
        if wild_a and wild_b:
            return np.zeros(5, dtype=float), True, err, msg
        if wild_a:
            return dim_b, False, err, msg
        if wild_b:
            return dim_a, False, err, msg
        return dim_a + dim_b, False, err, msg

    matched_div, num, denom = is_division(node)
    if matched_div and num is not None and denom is not None:
        dim_num, wild_num, err_num, msg_num = _propagate_dims_soft(num, var_dims)
        dim_denom, wild_denom, err_denom, msg_denom = _propagate_dims_soft(denom, var_dims)
        err = err_num + err_denom
        msg = msg_num or msg_denom
        if wild_num and wild_denom:
            return np.zeros(5, dtype=float), True, err, msg
        if wild_num:
            return -dim_denom, False, err, msg
        if wild_denom:
            return dim_num, False, err, msg
        return dim_num - dim_denom, False, err, msg

    # 4. Addition / Subtraction / Negation macros
    matched_neg, z = is_neg(node)
    if matched_neg and z is not None:
        return _propagate_dims_soft(z, var_dims)

    matched_add, a, b = is_add(node)
    if matched_add and a is not None and b is not None:
        dim_a, wild_a, err_a, msg_a = _propagate_dims_soft(a, var_dims)
        dim_b, wild_b, err_b, msg_b = _propagate_dims_soft(b, var_dims)
        err = err_a + err_b
        msg = msg_a or msg_b
        if wild_a and wild_b:
            return np.zeros(5, dtype=float), True, err, msg
        if wild_a:
            return dim_b, False, err, msg
        if wild_b:
            return dim_a, False, err, msg
        if not np.allclose(dim_a, dim_b):
            err += 1
            if not msg:
                msg = "Dimensional mismatch in Addition"
        return dim_a, False, err, msg

    matched_sub, a, b = is_sub(node)
    if matched_sub and a is not None and b is not None:
        dim_a, wild_a, err_a, msg_a = _propagate_dims_soft(a, var_dims)
        dim_b, wild_b, err_b, msg_b = _propagate_dims_soft(b, var_dims)
        err = err_a + err_b
        msg = msg_a or msg_b
        if wild_a and wild_b:
            return np.zeros(5, dtype=float), True, err, msg
        if wild_a:
            return dim_b, False, err, msg
        if wild_b:
            return dim_a, False, err, msg
        if not np.allclose(dim_a, dim_b):
            err += 1
            if not msg:
                msg = "Dimensional mismatch in Addition"
        return dim_a, False, err, msg

    # 5. Raw fallback EMLNode(L, R)
    if isinstance(node, EMLNode):
        dim_l, wild_l, err_l, msg_l = _propagate_dims_soft(node.left, var_dims)
        dim_r, wild_r, err_r, msg_r = _propagate_dims_soft(node.right, var_dims)
        err = err_l + err_r
        msg = msg_l or msg_r
        if (not wild_l and not np.allclose(dim_l, 0.0)) or (not wild_r and not np.allclose(dim_r, 0.0)):
            err += 1
            if not msg:
                msg = "Raw EMLNode arguments must be dimensionless"
        return np.zeros(5, dtype=float), False, err, msg

    raise TypeError(f"Unsupported node type for propagation: {type(node)}")


def get_dimensional_error(node: Expression, var_dims: dict[str, np.ndarray]) -> int:
    """Return the number of physical dimension violation errors in the tree."""
    _, _, err, _ = _propagate_dims_soft(node, var_dims)
    return err


def propagate_dimensions(node: Expression, var_dims: dict[str, np.ndarray]) -> np.ndarray:
    """Recursively propagate physical dimensions through an EML Expression tree.

    If there is a dimensional mismatch (e.g. mismatch in addition/subtraction,
    or non-dimensionless arguments in trigonometric/exponential subtrees),
    raises a ValueError.

    Parameters
    ----------
    node:
        Any Expression node.
    var_dims:
        Dictionary mapping variable names (features) to 5-element float dimension arrays.

    Returns
    -------
    np.ndarray
        5-element float dimension array representing the output unit vector.
    """
    dim, _, err, msg = _propagate_dims_soft(node, var_dims)
    if err > 0:
        raise ValueError(msg or f"Tree has {err} dimensional violations.")
    return dim
