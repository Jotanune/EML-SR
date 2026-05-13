#!/usr/bin/env python3
"""
Purpose: Run a manifest-driven benchmark suite and print a JSON summary.
Input: A benchmark manifest path plus dataset root and search configuration.
Output: JSON benchmark suite summary on stdout, with optional JSON and CSV artifact files.
Usage: python scripts/run_benchmark_suite.py <manifest_path> --dataset-root <dataset_root> --output results.json --summary-csv summary.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from eml_sr.data import run_benchmark_suite
from eml_sr.search import SearchConfig
from eml_sr.stabilization import (
    ComplexDomainStrategy,
    EMLNormStrategy,
    LethalPruningStrategy,
    SoftClippingStrategy,
)


def main(args: argparse.Namespace) -> dict[str, object]:
    """Run the benchmark suite and return a structured summary."""

    strategy = _build_strategy(args)
    use_case_features = args.variables is None
    config = SearchConfig(
        variables=tuple(_split_csv_argument(args.variables)) if args.variables else ("__manifest__",),
        population_size=args.population_size,
        generations=args.generations,
        max_depth=args.max_depth,
        elite_size=args.elite_size,
        mutation_rate=args.mutation_rate,
        crossover_rate=args.crossover_rate,
        tournament_size=args.tournament_size,
        random_seed=args.random_seed,
        macro_seed_ratio=args.macro_seed_ratio,
    )
    suite = run_benchmark_suite(
        manifest_path=args.manifest_path,
        dataset_root=args.dataset_root,
        config=config,
        strategy=strategy,
        required_successes=args.required_successes,
        use_case_features=use_case_features,
    )
    payload = _to_jsonable(asdict(suite))
    payload["run_context"] = {
        "manifest_path": str(Path(args.manifest_path)),
        "dataset_root": str(Path(args.dataset_root)),
        "strategy": args.strategy,
        "variable_source": "manifest" if use_case_features else "global",
        "variables": list(config.variables) if not use_case_features else None,
        "search_config": {
            "population_size": args.population_size,
            "generations": args.generations,
            "max_depth": args.max_depth,
            "elite_size": args.elite_size,
            "mutation_rate": args.mutation_rate,
            "crossover_rate": args.crossover_rate,
            "tournament_size": args.tournament_size,
            "random_seed": args.random_seed,
            "macro_seed_ratio": args.macro_seed_ratio,
            "required_successes": args.required_successes,
        },
    }

    if args.output:
        _write_json(Path(args.output), payload)
    if args.summary_csv:
        _write_summary_csv(Path(args.summary_csv), payload)

    return payload


def _build_strategy(args: argparse.Namespace):
    if args.strategy == "soft_clipping":
        return SoftClippingStrategy(
            output_limit=args.output_limit,
            exp_input_limit=args.exp_input_limit,
            positive_limit=args.positive_limit,
        )
    if args.strategy == "complex_domain":
        return ComplexDomainStrategy(imaginary_penalty=args.imaginary_penalty)
    if args.strategy == "lethal_pruning":
        return LethalPruningStrategy()
    if args.strategy == "eml_norm":
        return EMLNormStrategy(
            output_limit=args.output_limit,
            exp_input_limit=args.exp_input_limit,
        )

    raise ValueError(f"Unsupported strategy: {args.strategy}")


def _split_csv_argument(raw_value: str) -> list[str]:
    values = [part.strip() for part in raw_value.split(",") if part.strip()]
    if not values:
        raise ValueError("At least one variable must be provided.")

    return values


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _write_summary_csv(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "case_name",
                "success",
                "train_rmse",
                "test_rmse",
                "valid_ratio",
                "selection_source",
                "compiled_expression",
                "expected_formula",
            ],
        )
        writer.writeheader()
        for case in payload.get("case_results", []):
            writer.writerow(
                {
                    "case_name": case["case_name"],
                    "success": case["success"],
                    "train_rmse": case["train_rmse"],
                    "test_rmse": case["test_rmse"],
                    "valid_ratio": case["stability"]["valid_ratio"],
                    "selection_source": case["selection_source"],
                    "compiled_expression": case["compiled_expression"]["human_readable"],
                    "expected_formula": case["expected_formula"] or "",
                }
            )


def _to_jsonable(value):
    if is_dataclass(value):
        return _to_jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, complex):
        return {"real": value.real, "imag": value.imag}
    if hasattr(value, "free_symbols") or value.__class__.__module__.startswith("sympy"):
        return str(value)

    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run a manifest-driven benchmark suite and print JSON.")
    parser.add_argument("manifest_path", help="Path to the benchmark manifest CSV.")
    parser.add_argument("--dataset-root", required=True, help="Directory containing the benchmark CSV files.")
    parser.add_argument("--strategy", default="soft_clipping", choices=["soft_clipping", "complex_domain", "lethal_pruning", "eml_norm"])
    parser.add_argument(
        "--variables",
        help="Optional comma-separated variable names for every case. If omitted, each manifest row uses its own feature columns.",
    )
    parser.add_argument("--population-size", type=int, default=200)
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--elite-size", type=int, default=2)
    parser.add_argument("--mutation-rate", type=float, default=0.35)
    parser.add_argument("--crossover-rate", type=float, default=0.65)
    parser.add_argument("--tournament-size", type=int, default=3)
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--macro-seed-ratio", type=float, default=0.2)
    parser.add_argument("--required-successes", type=int, default=15)
    parser.add_argument("--output-limit", type=float, default=10.0)
    parser.add_argument("--exp-input-limit", type=float, default=10.0)
    parser.add_argument("--positive-limit", type=float, default=10.0)
    parser.add_argument("--imaginary-penalty", type=float, default=100.0)
    parser.add_argument("--output", help="Optional path to write the full JSON payload.")
    parser.add_argument("--summary-csv", help="Optional path to write a per-case CSV summary.")
    arguments = parser.parse_args()

    try:
        result = main(arguments)
        print(json.dumps(result, indent=2))
    except Exception as error:
        print(json.dumps({"error": str(error)}), file=sys.stderr)
        sys.exit(1)
