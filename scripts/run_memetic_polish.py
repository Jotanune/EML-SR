#!/usr/bin/env python3
"""
Memetic Search Experiment: run symbolic search with fast GA (maxiter=0)
and apply a final post-search SciPy Nelder-Mead optimization (maxiter=100)
on the best discovered tree to test exact rediscovery (success threshold <= 1e-6).
"""
import argparse
import math
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np
import scipy.optimize

from eml_sr.data import load_benchmark_cases_from_manifest, split_dataset
from eml_sr.data.benchmark import _to_search_dataset
from eml_sr.search import SearchConfig, SearchDataset
from eml_sr.search.engine import run_search, score_tree, collect_constants, replace_constants, _score_tree_without_optimization
from eml_sr.stabilization import SoftClippingStrategy, ComplexDomainStrategy
from eml_sr.compiler import compile_tree

MANIFEST_PATH = REPO_ROOT / "datasets/feynman/feynman_manifest.csv"
DATASET_ROOT  = REPO_ROOT / "datasets/feynman/generated"


def patch_scipy_maxiter(maxiter: int) -> None:
    """Monkey-patch the scipy maxiter used in score_tree / score_tree_numpy during GA search."""
    import eml_sr.search.engine as eng

    def _patched_score(tree, dataset, strategy, affine_transform=None, fit_affine=True):
        from eml_sr.search.engine import collect_constants, replace_constants, _score_tree_without_optimization
        initial_constants = collect_constants(tree)
        if initial_constants and maxiter > 0:
            def objective(params):
                candidate_tree, _ = replace_constants(tree, params)
                score = _score_tree_without_optimization(candidate_tree, dataset, strategy, affine_transform, fit_affine)
                return score.rmse if math.isfinite(score.rmse) else 1e9
            opt_res = scipy.optimize.minimize(
                objective,
                x0=np.array(initial_constants, dtype=float),
                method="Nelder-Mead",
                options={"maxiter": maxiter},
            )
            optimized_tree, _ = replace_constants(tree, opt_res.x)
            return _score_tree_without_optimization(optimized_tree, dataset, strategy, affine_transform, fit_affine)
        return _score_tree_without_optimization(tree, dataset, strategy, affine_transform, fit_affine)

    def _patched_score_np(tree, inputs_np, targets_np, strategy):
        from eml_sr.search.engine import collect_constants, replace_constants, _score_tree_numpy_without_optimization
        initial_constants = collect_constants(tree)
        if initial_constants and maxiter > 0:
            def objective(params):
                candidate_tree, _ = replace_constants(tree, params)
                score = _score_tree_numpy_without_optimization(candidate_tree, inputs_np, targets_np, strategy)
                return score.rmse if math.isfinite(score.rmse) else 1e9
            opt_res = scipy.optimize.minimize(
                objective,
                x0=np.array(initial_constants, dtype=float),
                method="Nelder-Mead",
                options={"maxiter": maxiter},
            )
            optimized_tree, _ = replace_constants(tree, opt_res.x)
            return _score_tree_numpy_without_optimization(optimized_tree, inputs_np, targets_np, strategy)
        return _score_tree_numpy_without_optimization(tree, inputs_np, targets_np, strategy)

    eng.score_tree = _patched_score
    eng.score_tree_numpy = _patched_score_np


def polish_tree(tree, dataset, strategy, affine_transform, fit_affine=False, maxiter=100):
    """Run a high-precision SciPy Nelder-Mead polish on the constants of a tree."""
    initial_constants = collect_constants(tree)
    if not initial_constants:
        print("[Polish] No tunable constant leaves in the tree structure.")
        return score_tree(tree, dataset, strategy, affine_transform, fit_affine)

    print(f"[Polish] Optimizing {len(initial_constants)} constant(s) with maxiter={maxiter}...")

    def objective(params):
        candidate_tree, _ = replace_constants(tree, params)
        score = _score_tree_without_optimization(candidate_tree, dataset, strategy, affine_transform, fit_affine)
        return score.rmse if math.isfinite(score.rmse) else 1e9

    opt_res = scipy.optimize.minimize(
        objective,
        x0=np.array(initial_constants, dtype=float),
        method="Nelder-Mead",
        options={"maxiter": maxiter, "xatol": 1e-12, "fatol": 1e-12},
    )

    polished_tree, _ = replace_constants(tree, opt_res.x)
    print(f"[Polish] Optimized constant values: {list(opt_res.x)}")
    return _score_tree_without_optimization(polished_tree, dataset, strategy, affine_transform, fit_affine)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", type=str, default="I.6.2a", help="Benchmark case name (e.g. I.6.2a or III.15.14)")
    parser.add_argument("--pop", type=int, default=200)
    parser.add_argument("--gen", type=int, default=100)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--strategy", type=str, default="soft_clipping", choices=["soft_clipping", "complex_domain"])
    args = parser.parse_args()

    # Load manifest and target case
    cases = list(load_benchmark_cases_from_manifest(MANIFEST_PATH, DATASET_ROOT))
    target_case = next((c for c in cases if c.name == args.case), None)
    if not target_case:
        print(f"Error: case '{args.case}' not found in manifest.")
        print(f"Available cases: {[c.name for c in cases[:10]]} ...")
        sys.exit(1)

    print("=" * 72)
    print(f"MEMETIC SEARCH EXPERIMENT - CASE: {args.case}")
    print(f"Target Formula: {target_case.expected_formula}")
    print("=" * 72)

    # Disable SciPy optimization during GA search for max speed
    patch_scipy_maxiter(0)

    if args.strategy == "complex_domain":
        strategy = ComplexDomainStrategy()
    else:
        strategy = SoftClippingStrategy()
    train_dataset, test_dataset = split_dataset(
        target_case.dataset, train_fraction=target_case.train_fraction, seed=target_case.split_seed
    )
    train_search_full = _to_search_dataset(train_dataset)
    test_search = _to_search_dataset(test_dataset)

    # Subsample training data to 100 points for GA search to prevent slow evaluations
    import random
    if len(train_search_full.samples) > 100:
        rng_sub = random.Random(42)
        indices = rng_sub.sample(range(len(train_search_full.samples)), 100)
        train_search = SearchDataset(
            samples=tuple(train_search_full.samples[i] for i in indices),
            targets=tuple(train_search_full.targets[i] for i in indices),
        )
    else:
        train_search = train_search_full

    # Run genetic search config
    config = SearchConfig(
        variables=target_case.dataset.features,
        population_size=args.pop,
        generations=args.gen,
        max_depth=args.depth,
        random_seed=args.seed,
    )

    t0 = time.time()
    search_result = run_search(train_search, config, strategy)
    ga_elapsed = time.time() - t0
    best_candidate = search_result.best_candidate

    print(f"\nGA search finished in {ga_elapsed:.2f}s.")
    print(f"Discovered tree structure: {best_candidate.tree.serialize()}")

    # Calculate score before polish (using existing constants)
    train_score_before = _score_tree_without_optimization(best_candidate.tree, train_search_full, strategy, best_candidate.affine_transform, fit_affine=False)
    test_score_before = _score_tree_without_optimization(best_candidate.tree, test_search, strategy, best_candidate.affine_transform, fit_affine=False)

    print("-" * 72)
    print(f"BEFORE POLISH:")
    print(f"  Train RMSE: {train_score_before.rmse:.7f}")
    print(f"  Test RMSE : {test_score_before.rmse:.7f}")
    print(f"  Formula   : {compile_tree(best_candidate.tree, best_candidate.affine_transform.scale, best_candidate.affine_transform.bias).human_readable}")
    print("-" * 72)

    # Apply SciPy Polish at the end (maxiter=200)
    t_opt_start = time.time()
    polished_score_train = polish_tree(
        best_candidate.tree, train_search_full, strategy, best_candidate.affine_transform, fit_affine=True, maxiter=200
    )
    polished_elapsed = time.time() - t_opt_start

    # Evaluate polished tree on test set
    polished_score_test = _score_tree_without_optimization(
        polished_score_train.tree, test_search, strategy, polished_score_train.affine_transform, fit_affine=False
    )

    print("-" * 72)
    print(f"AFTER POLISH (maxiter=100, elapsed={polished_elapsed:.3f}s):")
    print(f"  Train RMSE: {polished_score_train.rmse:.12f}")
    print(f"  Test RMSE : {polished_score_test.rmse:.12f}")

    compiled_polished = compile_tree(
        polished_score_train.tree,
        polished_score_train.affine_transform.scale,
        polished_score_train.affine_transform.bias
    )
    print(f"  Formula   : {compiled_polished.human_readable}")
    print(f"  SymPy Form: {compiled_polished.sympy_expression}")
    print("-" * 72)

    success = polished_score_test.rmse <= 1e-6
    if success:
        print(f"SUCCESS! Exact rediscovery achieved (RMSE <= 1e-6)!")
    else:
        print(f"No success achieved. RMSE remains > 1e-6.")


if __name__ == "__main__":
    main()
