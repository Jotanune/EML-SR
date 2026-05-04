"""Population search and fitness routines for EML-SR."""

from __future__ import annotations

from eml_sr.search.engine import (
    AffineTransform,
    CandidateScore,
    GenerationSummary,
    SearchConfig,
    SearchDataset,
    SearchResult,
    crossover_trees,
    generate_random_tree,
    mutate_tree,
    run_search,
    score_tree,
)

__all__ = [
    "AffineTransform",
    "CandidateScore",
    "GenerationSummary",
    "SearchConfig",
    "SearchDataset",
    "SearchResult",
    "crossover_trees",
    "generate_random_tree",
    "mutate_tree",
    "run_search",
    "score_tree",
]
