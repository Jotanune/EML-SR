"""Helpers for turning the official Feynman equation catalogs into CSV datasets."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import sympy


@dataclass(frozen=True, slots=True)
class FeynmanVariableRange:
    """Sampling bounds for one variable in a Feynman benchmark equation."""

    name: str
    low: float
    high: float


@dataclass(frozen=True, slots=True)
class FeynmanEquationSpec:
    """One equation entry from the official Feynman benchmark catalogs."""

    filename: str
    output_name: str
    formula: str
    variables: tuple[FeynmanVariableRange, ...]


def load_feynman_equation_catalog(path: str | Path) -> tuple[FeynmanEquationSpec, ...]:
    """Parse one official Feynman equation catalog CSV."""

    specs: list[FeynmanEquationSpec] = []
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            filename = (row.get("Filename") or "").strip()
            if not filename:
                continue

            variables: list[FeynmanVariableRange] = []
            for index in range(1, 11):
                variable_name = (row.get(f"v{index}_name") or "").strip()
                if not variable_name:
                    break

                variables.append(
                    FeynmanVariableRange(
                        name=variable_name,
                        low=float(row[f"v{index}_low"]),
                        high=float(row[f"v{index}_high"]),
                    )
                )
            specs.append(
                FeynmanEquationSpec(
                    filename=filename,
                    output_name=(row.get("Output") or "target").strip() or "target",
                    formula=(row["Formula"] or "").strip(),
                    variables=tuple(variables),
                )
            )

    return tuple(specs)


def materialize_feynman_datasets(
    specs: Sequence[FeynmanEquationSpec],
    output_dir: str | Path,
    sample_count: int = 256,
    random_seed: int = 0,
) -> int:
    """Generate CSV datasets by sampling the variable ranges in the equation catalog."""

    if sample_count < 1:
        raise ValueError("sample_count must be at least 1.")

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(random_seed)

    for spec in specs:
        rows = _sample_equation_rows(spec, sample_count, rng)
        _write_dataset_csv(destination / f"{spec.filename}.csv", spec, rows)

    return len(specs)


def generate_feynman_catalog_manifest(
    specs: Sequence[FeynmanEquationSpec],
    manifest_path: str | Path,
    train_fraction: float = 0.8,
    split_seed: int = 0,
    success_rmse: float = 1e-6,
    min_valid_ratio: float = 1.0,
) -> int:
    """Write a benchmark manifest directly from catalog metadata."""

    manifest_file = Path(manifest_path)
    manifest_file.parent.mkdir(parents=True, exist_ok=True)
    with manifest_file.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "name",
                "dataset",
                "target_column",
                "feature_columns",
                "expected_formula",
                "train_fraction",
                "split_seed",
                "success_rmse",
                "min_valid_ratio",
            ],
        )
        writer.writeheader()
        for spec in specs:
            writer.writerow(
                {
                    "name": spec.filename,
                    "dataset": f"{spec.filename}.csv",
                    "target_column": "target",
                    "feature_columns": ",".join(variable.name for variable in spec.variables),
                    "expected_formula": spec.formula,
                    "train_fraction": str(train_fraction),
                    "split_seed": str(split_seed),
                    "success_rmse": str(success_rmse),
                    "min_valid_ratio": str(min_valid_ratio),
                }
            )

    return len(specs)


def _sample_equation_rows(
    spec: FeynmanEquationSpec,
    sample_count: int,
    rng: np.random.Generator,
) -> list[dict[str, float]]:
    variable_names = tuple(variable.name for variable in spec.variables)
    evaluator = _build_evaluator(spec)
    collected_rows: list[dict[str, float]] = []
    attempts = 0

    while len(collected_rows) < sample_count:
        attempts += 1
        if attempts > 25:
            raise ValueError(f"Could not generate enough valid samples for {spec.filename}.")

        batch_size = max(32, (sample_count - len(collected_rows)) * 4)
        samples = {
            variable.name: rng.uniform(variable.low, variable.high, size=batch_size)
            for variable in spec.variables
        }
        evaluated = np.asarray(evaluator(*[samples[name] for name in variable_names]))
        if evaluated.ndim == 0:
            evaluated = np.full(batch_size, evaluated)

        mask = _valid_output_mask(evaluated)
        valid_targets = np.asarray(evaluated.real[mask], dtype=float)
        if valid_targets.size == 0:
            continue

        for row_index in range(valid_targets.size):
            row = {name: float(np.asarray(samples[name][mask], dtype=float)[row_index]) for name in variable_names}
            row["target"] = float(valid_targets[row_index])
            collected_rows.append(row)
            if len(collected_rows) == sample_count:
                break

    return collected_rows


def _build_evaluator(spec: FeynmanEquationSpec):
    symbols = {variable.name: sympy.Symbol(variable.name, real=True) for variable in spec.variables}
    expression = sympy.sympify(
        spec.formula,
        locals={
            **symbols,
            "pi": sympy.pi,
            "exp": sympy.exp,
            "sqrt": sympy.sqrt,
            "sin": sympy.sin,
            "cos": sympy.cos,
            "tan": sympy.tan,
            "tanh": sympy.tanh,
            "arcsin": sympy.asin,
            "arccos": sympy.acos,
            "ln": sympy.log,
        },
    )
    return sympy.lambdify(tuple(symbols[name] for name in symbols), expression, modules="numpy")


def _valid_output_mask(values: np.ndarray) -> np.ndarray:
    finite_real = np.isfinite(values.real)
    finite_imag = np.isfinite(values.imag)
    near_real = np.isclose(values.imag, 0.0, atol=1e-12)
    return finite_real & finite_imag & near_real


def _write_dataset_csv(
    path: Path,
    spec: FeynmanEquationSpec,
    rows: Iterable[dict[str, float]],
) -> None:
    fieldnames = [variable.name for variable in spec.variables] + ["target"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
