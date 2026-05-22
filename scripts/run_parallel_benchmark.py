#!/usr/bin/env python3
"""
Run the full Feynman benchmark suite using the ComplexDomainStrategy and a
Memetic Algorithm pipeline, parallelized using multiprocessing.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
import random
from concurrent.futures import ProcessPoolExecutor, as_completed

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np
import scipy.optimize

from eml_sr.data import load_benchmark_cases_from_manifest, split_dataset, summarize_benchmark_suite
from eml_sr.data.benchmark import _to_search_dataset, BenchmarkResult
from eml_sr.search import SearchConfig, SearchDataset
from eml_sr.search.engine import run_search, collect_constants, replace_constants, _score_tree_without_optimization, _score_tree_numpy_without_optimization
from eml_sr.search.dimensions import load_feynman_units, load_case_output_dimensions
from eml_sr.stabilization import ComplexDomainStrategy, SoftClippingStrategy
from eml_sr.compiler import compile_tree
from eml_sr.metrics.reporting import stability_report, StabilityReport

MANIFEST_PATH = REPO_ROOT / "datasets/feynman/feynman_manifest.csv"
DATASET_ROOT  = REPO_ROOT / "datasets/feynman/generated"


def patch_scipy_maxiter(maxiter: int) -> None:
    """Monkey-patch the scipy maxiter used in score_tree / score_tree_numpy during GA search."""
    import eml_sr.search.engine as eng
    from eml_sr.search.dimensions import get_dimensional_error
    from eml_sr.search.engine import CandidateScore, AffineTransform

    def _patched_score(
        tree,
        dataset,
        strategy,
        affine_transform=None,
        fit_affine=True,
        var_dims=None,
        dim_penalty_lambda=10.0,
    ):
        dim_error = get_dimensional_error(tree, var_dims) if var_dims is not None else 0
        base_score = _score_tree_without_optimization(
            tree, dataset, strategy, affine_transform, fit_affine
        )
        fitness = base_score.fitness
        if math.isfinite(fitness):
            fitness += dim_penalty_lambda * dim_error
        return CandidateScore(
            tree=base_score.tree,
            predictions=base_score.predictions,
            affine_transform=base_score.affine_transform,
            rmse=base_score.rmse,
            stability_penalty=base_score.stability_penalty,
            fitness=fitness,
            is_valid=base_score.is_valid and (dim_error == 0),
            events=base_score.events,
            dim_error=dim_error,
        )

    def _patched_score_np(
        tree,
        inputs_np,
        targets_np,
        strategy,
        var_dims=None,
        dim_penalty_lambda=10.0,
    ):
        dim_error = get_dimensional_error(tree, var_dims) if var_dims is not None else 0
        base_score = _score_tree_numpy_without_optimization(
            tree, inputs_np, targets_np, strategy
        )
        fitness = base_score.fitness
        if math.isfinite(fitness):
            fitness += dim_penalty_lambda * dim_error
        return CandidateScore(
            tree=base_score.tree,
            predictions=base_score.predictions,
            affine_transform=base_score.affine_transform,
            rmse=base_score.rmse,
            stability_penalty=base_score.stability_penalty,
            fitness=fitness,
            is_valid=base_score.is_valid and (dim_error == 0),
            events=base_score.events,
            dim_error=dim_error,
        )

    eng.score_tree = _patched_score
    eng.score_tree_numpy = _patched_score_np


def polish_tree(tree, dataset, strategy, affine_transform, fit_affine=True, maxiter=150):
    """Run a high-precision constant polish using JAX autograd and L-BFGS-B on CPU/GPU."""
    from eml_sr.search import polish_tree_jax
    return polish_tree_jax(
        tree,
        dataset,
        strategy,
        affine_transform,
        fit_affine=fit_affine,
        maxiter=maxiter,
    )


def execute_case_process(case_wrapper: dict) -> dict:
    """Worker function executed in child process to run search on one Case."""
    # Apply monkey patches in child process (essential for Windows multiprocessing)
    patch_scipy_maxiter(0)

    # Reconstruct variables from wrapper dict
    case = case_wrapper["case"]
    args_pop = case_wrapper["pop"]
    args_gen = case_wrapper["gen"]
    args_depth = case_wrapper["depth"]
    args_maxiter = case_wrapper["maxiter"]
    args_seed = case_wrapper["seed"]
    args_selection = case_wrapper["selection"]
    args_complexity_lambda = case_wrapper["complexity_lambda"]
    args_periodic_polish_interval = case_wrapper["periodic_polish_interval"]
    feynman_units = case_wrapper["feynman_units"]

    t0 = time.time()
    strategy = ComplexDomainStrategy()

    train_dataset, test_dataset = split_dataset(
        case.dataset, train_fraction=case.train_fraction, seed=case.split_seed
    )
    train_search_full = _to_search_dataset(train_dataset)
    test_search = _to_search_dataset(test_dataset)

    # Subsample training data to 100 points for GA search to prevent slow evaluations
    if len(train_search_full.samples) > 100:
        rng_sub = random.Random(42)
        indices = rng_sub.sample(range(len(train_search_full.samples)), 100)
        train_search = SearchDataset(
            samples=tuple(train_search_full.samples[i] for i in indices),
            targets=tuple(train_search_full.targets[i] for i in indices),
        )
    else:
        train_search = train_search_full

    # Subsample training data to 500 points for polishing step to prevent slow evaluations
    if len(train_search_full.samples) > 500:
        rng_sub = random.Random(42)
        indices = rng_sub.sample(range(len(train_search_full.samples)), 500)
        train_search_polish = SearchDataset(
            samples=tuple(train_search_full.samples[i] for i in indices),
            targets=tuple(train_search_full.targets[i] for i in indices),
        )
    else:
        train_search_polish = train_search_full

    resolved_depth = args_depth
    if args_depth == 23 and case.name != "I.6.2a":
        resolved_depth = 13

    config = SearchConfig(
        variables=case.dataset.features,
        population_size=args_pop,
        generations=args_gen,
        max_depth=resolved_depth,
        random_seed=args_seed,
        selection_method=args_selection,
        complexity_lambda=args_complexity_lambda,
        periodic_polish_interval=args_periodic_polish_interval,
    )

    case_var_dims = {}
    if feynman_units:
        for var in case.dataset.features:
            if var in feynman_units:
                case_var_dims[var] = feynman_units[var]
            else:
                case_var_dims[var] = np.zeros(5, dtype=float)

    # Run GA search (Nelder-Mead disabled during GA)
    search_result = run_search(train_search, config, strategy, var_dims=case_var_dims if feynman_units else None)
    best_candidate = search_result.best_candidate

    # High-precision Nelder-Mead polish on subsampled train dataset (max 500 points)
    polished_train = polish_tree(
        best_candidate.tree,
        train_search_polish,
        strategy,
        best_candidate.affine_transform,
        fit_affine=True,
        maxiter=args_maxiter,
    )

    # Re-score on full train dataset to get true full-train score
    polished_train = _score_tree_without_optimization(
        polished_train.tree,
        train_search_full,
        strategy,
        polished_train.affine_transform,
        fit_affine=False,
    )

    # Evaluate polished candidate on full test dataset
    polished_test = _score_tree_without_optimization(
        polished_train.tree,
        test_search,
        strategy,
        polished_train.affine_transform,
        fit_affine=False,
    )

    evaluation_results = [strategy.evaluate(polished_train.tree, sample) for sample in case.dataset.samples]
    stability = stability_report(evaluation_results)

    success = polished_test.rmse <= case.success_rmse and stability.valid_ratio >= case.min_valid_ratio
    compiled_expr = compile_tree(
        polished_train.tree,
        polished_train.affine_transform.scale,
        polished_train.affine_transform.bias,
    )

    elapsed = time.time() - t0

    # Return serialized version to pass back to main process cleanly
    return {
        "case_name": case.name,
        "best_tree_serialization": polished_train.tree.serialize(),
        "compiled_expression_str": compiled_expr.human_readable,
        "compiled_expression_sympy": str(compiled_expr.sympy_expression),
        "train_rmse": polished_train.rmse,
        "test_rmse": polished_test.rmse,
        "train_penalty": polished_train.stability_penalty,
        "test_penalty": polished_test.stability_penalty,
        "stability_valid_ratio": stability.valid_ratio,
        "success": success,
        "expected_formula": case.expected_formula,
        "generations_completed": search_result.generations_completed,
        "elapsed": elapsed,
        "history": [
            {
                "generation": h.generation,
                "best_fitness": h.best_fitness,
                "best_rmse": h.best_rmse,
                "best_penalty": h.best_penalty,
                "best_serialization": h.best_serialization,
            }
            for h in search_result.history
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pop", type=int, default=100, help="GA population size")
    parser.add_argument("--gen", type=int, default=50, help="GA generations")
    parser.add_argument("--depth", type=int, default=23, help="GA max depth")
    parser.add_argument("--maxiter", type=int, default=150, help="SciPy polish max iterations")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--selection", type=str, default="nsga2", choices=["standard", "nsga2"], help="Selection method")
    parser.add_argument("--complexity-lambda", type=float, default=0.0, help="Complexity penalty lambda")
    parser.add_argument("--periodic-polish-interval", type=int, default=15, help="Co-evolution constant polish interval")
    parser.add_argument("--workers", type=int, default=6, help="Number of parallel processes")
    parser.add_argument("--output-dir", type=str, default=None, help="Custom output directory")
    args = parser.parse_args()

    # Load cases
    cases = list(load_benchmark_cases_from_manifest(MANIFEST_PATH, DATASET_ROOT))
    total = len(cases)

    # Output directory setup
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.output_dir) if args.output_dir else REPO_ROOT / f"artifacts/feynman-benchmark/parallel-complex-{timestamp}"
    catalogs_dir = REPO_ROOT / "datasets/feynman/catalogs"

    try:
        feynman_units = load_feynman_units(catalogs_dir)
        print(f"Loaded physical dimensions for {len(feynman_units)} variables.")
    except Exception as e:
        feynman_units = {}
        print(f"Warning: Could not load physical dimensions catalogs: {e}")

    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(f"LAUNCHING PARALLEL COMPLEX MEMETIC BENCHMARK")
    print(f"Configuration:")
    print(f"  Population size  : {args.pop}")
    print(f"  Generations      : {args.gen}")
    print(f"  Max depth        : {args.depth}")
    print(f"  Polish maxiter   : {args.maxiter}")
    print(f"  Selection method : {args.selection}")
    print(f"  Complexity lambda: {args.complexity_lambda}")
    print(f"  Periodic polish  : {args.periodic_polish_interval}")
    print(f"  Workers          : {args.workers}")
    print(f"  Output directory : {out_dir}")
    print("=" * 80)

    # Prepare cases wrappers to send to child processes
    wrappers = []
    for case in cases:
        wrappers.append({
            "case": case,
            "pop": args.pop,
            "gen": args.gen,
            "depth": args.depth,
            "maxiter": args.maxiter,
            "seed": args.seed,
            "selection": args.selection,
            "complexity_lambda": args.complexity_lambda,
            "periodic_polish_interval": args.periodic_polish_interval,
            "feynman_units": feynman_units,
        })

    results = []
    successful_cases = 0
    t_suite_start = time.time()

    print(f"Running search for {total} cases using {args.workers} workers...")

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(execute_case_process, w): w["case"].name for w in wrappers}

        for idx, future in enumerate(as_completed(futures), 1):
            case_name = futures[future]
            try:
                res = future.result()
                results.append(res)

                success = res["success"]
                tick = "*" if success else " "
                if success:
                    successful_cases += 1

                rmse_val = res["test_rmse"]
                rmse_str = f"{rmse_val:.6f}" if math.isfinite(rmse_val) else "   inf"
                elapsed = res["elapsed"]
                elapsed_total = time.time() - t_suite_start
                eta = (elapsed_total / idx) * (total - idx)

                print(
                    f"[{idx:3d}/{total}] {tick} {case_name:22s}  "
                    f"testRMSE={rmse_str}  {elapsed:.1f}s  ETA={eta/60:.1f}min",
                    flush=True,
                )
            except Exception as e:
                print(f"Error executing case {case_name}: {e}", file=sys.stderr)

    test_rmses = [r["test_rmse"] for r in results if math.isfinite(r["test_rmse"])]
    test_rmses_s = sorted(test_rmses)
    n = len(test_rmses_s) if test_rmses_s else 1
    mean_rmse = sum(test_rmses_s)/n if test_rmses_s else float('inf')
    median_rmse = test_rmses_s[n//2] if test_rmses_s else float('inf')

    print()
    print("=" * 80)
    print(f"COMPLEX MEMETIC BENCHMARK RESULTS")
    print("=" * 80)
    print(f"  Total Cases          : {total}")
    print(f"  Successes (<=1e-6)   : {successful_cases} ({successful_cases/total*100:.1f}%)")
    print(f"  Avg test RMSE        : {mean_rmse:.6f}")
    print(f"  Median test RMSE     : {median_rmse:.6f}")
    print(f"  RMSE < 1e-6          : {sum(1 for r in test_rmses_s if r <= 1e-6)}")
    print(f"  RMSE < 0.001         : {sum(1 for r in test_rmses_s if r < 0.001)}")
    print(f"  RMSE < 0.25          : {sum(1 for r in test_rmses_s if r < 0.25)}")
    print(f"  RMSE < 0.50          : {sum(1 for r in test_rmses_s if r < 0.5)}")
    print(f"  RMSE < 1.00          : {sum(1 for r in test_rmses_s if r < 1.0)}")
    total_elapsed = time.time() - t_suite_start
    print(f"  Total Elapsed Time   : {total_elapsed/60:.1f} min")
    print("=" * 80)

    # Save results json
    payload = {
        "case_results": [
            {
                "case_name": r["case_name"],
                "success": r["success"],
                "train_rmse": r["train_rmse"],
                "test_rmse": r["test_rmse"],
                "stability": {
                    "valid_ratio": r["stability_valid_ratio"],
                    "non_finite_ratio": 1.0 - r["stability_valid_ratio"],
                },
                "selection_source": "search",
                "compiled_expression": {
                    "human_readable": r["compiled_expression_str"],
                    "sympy_expression": r["compiled_expression_sympy"],
                },
                "expected_formula": r["expected_formula"],
            }
            for r in results
        ],
        "total_cases": total,
        "successful_cases": successful_cases,
        "success_rate": successful_cases / total,
        "meets_rediscovery_target": successful_cases >= 15,
    }

    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # Save CSV
    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_name", "success", "train_rmse", "test_rmse", "valid_ratio", "expr", "expected"])
        for r in results:
            w.writerow([
                r["case_name"], r["success"],
                r["train_rmse"], r["test_rmse"],
                r["stability_valid_ratio"],
                r["compiled_expression_str"],
                r["expected_formula"] or "",
            ])

    print(f"\nSaved results to {out_dir}")


if __name__ == "__main__":
    main()
