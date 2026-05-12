"""Population search and fitness routines for EML-SR."""

from __future__ import annotations

from eml_sr.search.engine import (
    AffineTransform,
    CandidateScore,
    GenerationSummary,
    SearchConfig,
    SearchDataset,
    SearchResult,
    build_division_macro,
    build_macro_seed_library,
    build_product_macro,
    crear_macro_division,
    crear_macro_producto,
    crossover_trees,
    generate_random_tree,
    initialize_population,
    mutate_tree,
    run_search,
    score_tree,
    score_tree_numpy,
)

__all__ = [
    "AffineTransform",
    "CandidateScore",
    "GenerationSummary",
    "SearchConfig",
    "SearchDataset",
    "SearchResult",
    "build_division_macro",
    "build_macro_seed_library",
    "build_product_macro",
    "crear_macro_division",
    "crear_macro_producto",
    "crossover_trees",
    "generate_random_tree",
    "initialize_population",
    "mutate_tree",
    "run_search",
    "score_tree",
    "score_tree_numpy",
]
