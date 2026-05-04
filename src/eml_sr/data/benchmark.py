"""Benchmark case loading and execution helpers."""

from __future__ import annotations

import csv
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Sequence

from eml_sr.ast import ConstantOne, VariableLeaf
from eml_sr.compiler import CompiledExpression, compile_tree
from eml_sr.data.io import TabularDataset, load_csv_dataset, split_dataset
from eml_sr.metrics.reporting import StabilityReport, stability_report
from eml_sr.search import CandidateScore, GenerationSummary, SearchConfig, SearchDataset, run_search, score_tree
from eml_sr.stabilization import EvaluationResult, StabilizationStrategy, evaluate_expression


@dataclass(frozen=True, slots=True)
class BenchmarkCase:
    """Configuration for a benchmark regression case."""

    name: str
    dataset: TabularDataset
    expected_formula: str | None = None
    train_fraction: float = 0.8
    split_seed: int = 0
    success_rmse: float = 1e-6
    min_valid_ratio: float = 1.0

    def __post_init__(self) -> None:
        normalized_name = self.name.strip()
        if not normalized_name:
            raise ValueError("BenchmarkCase name must be non-empty.")
        if not 0.0 < self.train_fraction < 1.0:
            raise ValueError("train_fraction must be between 0 and 1.")
        if self.success_rmse < 0.0:
            raise ValueError("success_rmse must be non-negative.")
        if not 0.0 <= self.min_valid_ratio <= 1.0:
            raise ValueError("min_valid_ratio must be between 0 and 1.")

        object.__setattr__(self, "name", normalized_name)


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    """Outcome of executing one benchmark case."""

    case_name: str
    best_tree_serialization: str
    compiled_expression: CompiledExpression
    train_rmse: float
    test_rmse: float
    train_penalty: float
    test_penalty: float
    stability: StabilityReport
    success: bool
    expected_formula: str | None
    generations_completed: int
    history: tuple[GenerationSummary, ...]
    selection_source: str


@dataclass(frozen=True, slots=True)
class BenchmarkSuiteResult:
    """Aggregated milestone view over multiple benchmark results."""

    case_results: tuple[BenchmarkResult, ...]
    total_cases: int
    successful_cases: int
    success_rate: float
    required_successes: int
    meets_rediscovery_target: bool


def benchmark_case_from_csv(
    name: str,
    path: str | Path,
    target_column: str,
    feature_columns: Sequence[str] | None = None,
    expected_formula: str | None = None,
    train_fraction: float = 0.8,
    split_seed: int = 0,
    success_rmse: float = 1e-6,
    min_valid_ratio: float = 1.0,
) -> BenchmarkCase:
    """Create a benchmark case from a CSV file."""

    dataset = load_csv_dataset(path, target_column=target_column, feature_columns=feature_columns)
    return BenchmarkCase(
        name=name,
        dataset=dataset,
        expected_formula=expected_formula,
        train_fraction=train_fraction,
        split_seed=split_seed,
        success_rmse=success_rmse,
        min_valid_ratio=min_valid_ratio,
    )


def load_benchmark_cases_from_manifest(
    manifest_path: str | Path,
    dataset_root: str | Path,
) -> tuple[BenchmarkCase, ...]:
    """Load benchmark cases from a CSV manifest, suitable for Feynman-style suites."""

    base_path = Path(dataset_root)
    cases: list[BenchmarkCase] = []
    with Path(manifest_path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if not row:
                continue

            cases.append(
                benchmark_case_from_csv(
                    name=row["name"],
                    path=base_path / row["dataset"],
                    target_column=row["target_column"],
                    feature_columns=_parse_optional_list(row.get("feature_columns")),
                    expected_formula=row.get("expected_formula") or None,
                    train_fraction=float(row.get("train_fraction", 0.8)),
                    split_seed=int(row.get("split_seed", 0)),
                    success_rmse=float(row.get("success_rmse", 1e-6)),
                    min_valid_ratio=float(row.get("min_valid_ratio", 1.0)),
                )
            )

    return tuple(cases)


def generate_feynman_manifest(
    dataset_root: str | Path,
    manifest_path: str | Path,
    train_fraction: float = 0.8,
    split_seed: int = 0,
    success_rmse: float = 1e-6,
    min_valid_ratio: float = 1.0,
) -> int:
    """Generate a benchmark manifest from a directory of CSV benchmark files."""

    dataset_directory = Path(dataset_root)
    if not dataset_directory.exists():
        raise ValueError(f"Dataset root does not exist: {dataset_directory}")
    if not dataset_directory.is_dir():
        raise ValueError(f"Dataset root must be a directory: {dataset_directory}")

    rows: list[dict[str, str]] = []
    for csv_path in sorted(dataset_directory.glob("*.csv")):
        header = _read_csv_header(csv_path)
        target_column = _infer_target_column(header)
        feature_columns = [column for column in header if column != target_column]
        if not feature_columns:
            raise ValueError(f"Dataset '{csv_path.name}' must contain at least one feature column.")

        rows.append(
            {
                "name": csv_path.stem,
                "dataset": csv_path.name,
                "target_column": target_column,
                "feature_columns": ",".join(feature_columns),
                "expected_formula": "",
                "train_fraction": str(train_fraction),
                "split_seed": str(split_seed),
                "success_rmse": str(success_rmse),
                "min_valid_ratio": str(min_valid_ratio),
            }
        )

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
        writer.writerows(rows)

    return len(rows)


def run_benchmark_case(
    case: BenchmarkCase,
    config: SearchConfig,
    strategy: StabilizationStrategy,
) -> BenchmarkResult:
    """Run one benchmark case end-to-end and evaluate milestone success."""

    _validate_search_variables(case, config)
    train_dataset, test_dataset = split_dataset(case.dataset, train_fraction=case.train_fraction, seed=case.split_seed)
    train_search = _to_search_dataset(train_dataset)
    test_search = _to_search_dataset(test_dataset)

    search_result = run_search(train_search, config, strategy)
    seed_candidates = _score_seed_library(train_search, case.dataset.features, strategy)
    selected_candidate, selection_source = _pick_best_candidate(search_result.best_candidate, seed_candidates)

    train_score = score_tree(
        selected_candidate.tree,
        train_search,
        strategy,
        affine_transform=selected_candidate.affine_transform,
        fit_affine=False,
    )
    test_score = score_tree(
        selected_candidate.tree,
        test_search,
        strategy,
        affine_transform=selected_candidate.affine_transform,
        fit_affine=False,
    )
    evaluation_results = _evaluate_dataset(selected_candidate.tree, case.dataset, strategy)
    stability = stability_report(evaluation_results)
    compiled_expression = compile_tree(
        selected_candidate.tree,
        scale=selected_candidate.affine_transform.scale,
        bias=selected_candidate.affine_transform.bias,
    )
    success = (
        train_score.rmse <= case.success_rmse
        and test_score.rmse <= case.success_rmse
        and stability.valid_ratio >= case.min_valid_ratio
    )

    return BenchmarkResult(
        case_name=case.name,
        best_tree_serialization=selected_candidate.tree.serialize(),
        compiled_expression=compiled_expression,
        train_rmse=train_score.rmse,
        test_rmse=test_score.rmse,
        train_penalty=train_score.stability_penalty,
        test_penalty=test_score.stability_penalty,
        stability=stability,
        success=success,
        expected_formula=case.expected_formula,
        generations_completed=search_result.generations_completed,
        history=search_result.history,
        selection_source=selection_source,
    )


def run_benchmark_suite(
    manifest_path: str | Path,
    dataset_root: str | Path,
    config: SearchConfig,
    strategy: StabilizationStrategy,
    required_successes: int = 15,
    use_case_features: bool = False,
) -> BenchmarkSuiteResult:
    """Run every case in a manifest and summarize rediscovery progress."""

    cases = load_benchmark_cases_from_manifest(manifest_path, dataset_root)
    results = tuple(
        run_benchmark_case(case, _resolve_case_config(case, config, use_case_features), strategy)
        for case in cases
    )
    return summarize_benchmark_suite(results, required_successes=required_successes)


def summarize_benchmark_suite(
    results: Iterable[BenchmarkResult],
    required_successes: int = 15,
) -> BenchmarkSuiteResult:
    """Summarize rediscovery progress across a benchmark suite."""

    result_list = tuple(results)
    if not result_list:
        raise ValueError("summarize_benchmark_suite requires at least one benchmark result.")
    if required_successes < 1:
        raise ValueError("required_successes must be at least 1.")

    successful_cases = sum(1 for result in result_list if result.success)
    return BenchmarkSuiteResult(
        case_results=result_list,
        total_cases=len(result_list),
        successful_cases=successful_cases,
        success_rate=successful_cases / len(result_list),
        required_successes=required_successes,
        meets_rediscovery_target=successful_cases >= required_successes,
    )


def _validate_search_variables(case: BenchmarkCase, config: SearchConfig) -> None:
    missing = sorted(set(config.variables) - set(case.dataset.features))
    if missing:
        raise ValueError(f"SearchConfig variables are missing from the benchmark dataset: {', '.join(missing)}")


def _resolve_case_config(
    case: BenchmarkCase,
    config: SearchConfig,
    use_case_features: bool,
) -> SearchConfig:
    if not use_case_features:
        return config

    return replace(config, variables=case.dataset.features)


def _to_search_dataset(dataset: TabularDataset) -> SearchDataset:
    return SearchDataset(samples=dataset.samples, targets=dataset.targets)


def _score_seed_library(
    dataset: SearchDataset,
    variables: Sequence[str],
    strategy: StabilizationStrategy,
) -> tuple[CandidateScore, ...]:
    seeds = [ConstantOne()]
    seeds.extend(VariableLeaf(variable) for variable in variables)
    return tuple(score_tree(tree, dataset, strategy) for tree in seeds)


def _pick_best_candidate(
    searched: CandidateScore,
    seeded: Iterable[CandidateScore],
) -> tuple[CandidateScore, str]:
    best = searched
    source = "search"
    for candidate in seeded:
        if _candidate_key(candidate) < _candidate_key(best):
            best = candidate
            source = "seed_library"

    return best, source


def _evaluate_dataset(
    tree,
    dataset: TabularDataset,
    strategy: StabilizationStrategy,
) -> tuple[EvaluationResult, ...]:
    return tuple(evaluate_expression(tree, sample, strategy) for sample in dataset.samples)


def _candidate_key(candidate: CandidateScore) -> tuple[float, float, float, str]:
    return (
        candidate.fitness,
        candidate.rmse,
        candidate.stability_penalty,
        candidate.tree.depth(),
        len(candidate.tree.serialize()),
        candidate.tree.serialize(),
    )


def _parse_optional_list(raw_value: str | None) -> tuple[str, ...] | None:
    if raw_value is None or not raw_value.strip():
        return None

    return tuple(part.strip() for part in raw_value.split(",") if part.strip())


def _read_csv_header(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration as error:
            raise ValueError(f"Dataset '{path.name}' is empty.") from error

    cleaned = [column.strip() for column in header if column.strip()]
    if not cleaned:
        raise ValueError(f"Dataset '{path.name}' has an empty header.")

    return cleaned


def _infer_target_column(header: Sequence[str]) -> str:
    for candidate in ("target", "y", "output"):
        if candidate in header:
            return candidate

    return header[-1]


__all__ = [
    "BenchmarkCase",
    "BenchmarkResult",
    "BenchmarkSuiteResult",
    "benchmark_case_from_csv",
    "generate_feynman_manifest",
    "load_benchmark_cases_from_manifest",
    "run_benchmark_case",
    "run_benchmark_suite",
    "summarize_benchmark_suite",
]
