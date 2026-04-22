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
    summarize_benchmark_suite,
)
from eml_sr.data.io import TabularDataset, load_csv_dataset, split_dataset

__all__ = [
    "BenchmarkCase",
    "BenchmarkResult",
    "BenchmarkSuiteResult",
    "TabularDataset",
    "benchmark_case_from_csv",
    "generate_feynman_manifest",
    "load_benchmark_cases_from_manifest",
    "load_csv_dataset",
    "run_benchmark_case",
    "split_dataset",
    "summarize_benchmark_suite",
]
