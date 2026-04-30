"""Dataset loading and benchmark adapters for EML-SR."""

from __future__ import annotations

from eml_sr.data.benchmark import (
    BenchmarkCase,
    BenchmarkResult,
    BenchmarkSuiteResult,
    benchmark_case_from_csv,
    generate_feynman_manifest,
    load_benchmark_cases_from_manifest,
    run_benchmark_case,
    run_benchmark_suite,
    summarize_benchmark_suite,
)
from eml_sr.data.feynman import (
    FeynmanEquationSpec,
    FeynmanVariableRange,
    generate_feynman_catalog_manifest,
    load_feynman_equation_catalog,
    materialize_feynman_datasets,
)
from eml_sr.data.io import TabularDataset, load_csv_dataset, split_dataset

__all__ = [
    "BenchmarkCase",
    "BenchmarkResult",
    "BenchmarkSuiteResult",
    "FeynmanEquationSpec",
    "FeynmanVariableRange",
    "TabularDataset",
    "benchmark_case_from_csv",
    "generate_feynman_catalog_manifest",
    "generate_feynman_manifest",
    "load_feynman_equation_catalog",
    "load_benchmark_cases_from_manifest",
    "load_csv_dataset",
    "materialize_feynman_datasets",
    "run_benchmark_case",
    "run_benchmark_suite",
    "split_dataset",
    "summarize_benchmark_suite",
]
