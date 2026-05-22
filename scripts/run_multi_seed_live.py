#!/usr/bin/env python3
"""
Multi-seed memetic search with live output.
Runs pop=150, gen=60, depth=5 across 10 seeds, applying Nelder-Mead polish at the end.
"""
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
from eml_sr.search import SearchConfig
from eml_sr.search.engine import run_search, score_tree, collect_constants, replace_constants, _score_tree_without_optimization, _score_tree_numpy_without_optimization
from eml_sr.stabilization import SoftClippingStrategy
from eml_sr.compiler import compile_tree

MANIFEST_PATH = REPO_ROOT / "datasets/feynman/feynman_manifest.csv"
DATASET_ROOT  = REPO_ROOT / "datasets/feynman/generated"


def patch_scipy_maxiter(maxiter: int) -> None:
    import eml_sr.search.engine as eng
    def _patched_score_np(tree, inputs_np, targets_np, strategy):
        return _score_tree_numpy_without_optimization(tree, inputs_np, targets_np, strategy)
    eng.score_tree_numpy = _patched_score_np


def polish_tree(tree, dataset, strategy, affine_transform, maxiter=100):
    initial_constants = collect_constants(tree)
    if not initial_constants:
        return _score_tree_without_optimization(tree, dataset, strategy, affine_transform, fit_affine=False)

    def objective(params):
        candidate_tree, _ = replace_constants(tree, params)
        score = _score_tree_without_optimization(candidate_tree, dataset, strategy, affine_transform, fit_affine=False)
        return score.rmse if math.isfinite(score.rmse) else 1e9

    opt_res = scipy.optimize.minimize(
        objective,
        x0=np.array(initial_constants, dtype=float),
        method="Nelder-Mead",
        options={"maxiter": maxiter, "xatol": 1e-12, "fatol": 1e-12},
    )
    polished_tree, _ = replace_constants(tree, opt_res.x)
    return _score_tree_without_optimization(polished_tree, dataset, strategy, affine_transform, fit_affine=False)


def run_experiment(case_name: str, seed: int, pop: int, gen: int, depth: int):
    cases = list(load_benchmark_cases_from_manifest(MANIFEST_PATH, DATASET_ROOT))
    case = next((c for c in cases if c.name == case_name), None)
    if not case:
        raise ValueError(f"Case {case_name} not found")

    strategy = SoftClippingStrategy()
    train_dataset, test_dataset = split_dataset(case.dataset, train_fraction=case.train_fraction, seed=case.split_seed)
    train_search = _to_search_dataset(train_dataset)
    test_search = _to_search_dataset(test_dataset)

    config = SearchConfig(
        variables=case.dataset.features,
        population_size=pop,
        generations=gen,
        max_depth=depth,
        random_seed=seed,
    )

    t0 = time.time()
    search_result = run_search(train_search, config, strategy)
    ga_time = time.time() - t0
    best_candidate = search_result.best_candidate

    test_score_before = _score_tree_without_optimization(best_candidate.tree, test_search, strategy, best_candidate.affine_transform, fit_affine=False)

    t1 = time.time()
    polished_train = polish_tree(best_candidate.tree, train_search, strategy, best_candidate.affine_transform, maxiter=100)
    opt_time = time.time() - t1

    test_score_after = _score_tree_without_optimization(polished_train.tree, test_search, strategy, best_candidate.affine_transform, fit_affine=False)

    compiled = compile_tree(polished_train.tree, polished_train.affine_transform.scale, polished_train.affine_transform.bias)

    return {
        "ga_time": ga_time,
        "opt_time": opt_time,
        "before_rmse": test_score_before.rmse,
        "after_rmse": test_score_after.rmse,
        "formula": compiled.human_readable,
        "success": test_score_after.rmse <= 1e-6,
    }


def main():
    patch_scipy_maxiter(0)
    print("=" * 80)
    print("LIVE MULTI-SEED MEMETIC SEARCH (pop=150, gen=60, depth=5)")
    print("=" * 80)

    for seed in range(10):
        t_start = time.time()
        res = run_experiment("I.6.2a", seed, pop=150, gen=60, depth=5)
        elapsed = time.time() - t_start
        status = "SUCCESS!" if res["success"] else "No success"
        print(
            f"Seed {seed:<2} | GA: {res['ga_time']:.1f}s | Opt: {res['opt_time']:.1f}s | "
            f"Before RMSE: {res['before_rmse']:.6f} | After RMSE: {res['after_rmse']:.8f} | "
            f"{status} | {res['formula'][:60]}",
            flush=True
        )


if __name__ == "__main__":
    main()
