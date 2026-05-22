#!/usr/bin/env python3
"""
Benchmark runner con progreso línea a línea, usando la API real de eml_sr.

Uso:
  python scripts/run_benchmark_progress.py [--pop N] [--gen N] [--depth N] [--maxiter N]

El flag --maxiter controla las iteraciones de SciPy para constantes efímeras.
  0  → sin optimización de constantes (más rápido, menos preciso)
  10 → moderado (recomendado para benchmarks comparativos)
  30 → máximo (lento, mejor calidad)
"""
from __future__ import annotations
import argparse
import csv
import math
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import scipy.optimize  # noqa: F401  (confirma que scipy está disponible)
from eml_sr.data import load_benchmark_cases_from_manifest, run_benchmark_case, summarize_benchmark_suite
from eml_sr.search import SearchConfig
from eml_sr.search import engine as _engine_mod
from eml_sr.stabilization import SoftClippingStrategy

MANIFEST_PATH = REPO_ROOT / "datasets/feynman/feynman_manifest.csv"
DATASET_ROOT  = REPO_ROOT / "datasets/feynman/generated"
OUTPUT_CSV    = REPO_ROOT / "artifacts/benchmark_post_task3.csv"


def patch_scipy_maxiter(maxiter: int) -> None:
    """Monkey-patch the scipy maxiter used in score_tree / score_tree_numpy."""
    import eml_sr.search.engine as eng
    _orig_score = eng.score_tree
    _orig_score_np = eng.score_tree_numpy

    def _patched_score(tree, dataset, strategy, affine_transform=None, fit_affine=True):
        from eml_sr.search.engine import collect_constants, replace_constants, _score_tree_without_optimization
        import numpy as np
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
        import numpy as np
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


def main(pop: int, gen: int, depth: int, maxiter: int) -> None:
    if maxiter != 30:
        print(f"[info] Parcheando SciPy maxiter={maxiter} (original=30)", flush=True)
        patch_scipy_maxiter(maxiter)

    strategy = SoftClippingStrategy()
    cases = list(load_benchmark_cases_from_manifest(MANIFEST_PATH, DATASET_ROOT))
    total = len(cases)
    tag = f"pop={pop}, gen={gen}, depth={depth}, maxiter={maxiter}"
    print(f"Lanzando benchmark: {total} ecuaciones - {tag}", flush=True)
    print("-" * 72, flush=True)

    results = []
    t_suite_start = time.time()
    for i, case in enumerate(cases, 1):
        case_config = SearchConfig(
            variables=case.dataset.features,
            population_size=pop,
            generations=gen,
            max_depth=depth,
        )
        t0 = time.time()
        result = run_benchmark_case(case, case_config, strategy)
        elapsed = time.time() - t0
        results.append(result)

        rmse_str = f"{result.test_rmse:.5f}" if math.isfinite(result.test_rmse) else "   inf"
        tick = "*" if result.success else " "
        elapsed_total = time.time() - t_suite_start
        eta = (elapsed_total / i) * (total - i)
        print(
            f"[{i:3d}/{total}] {tick} {case.name:22s}  "
            f"testRMSE={rmse_str}  {elapsed:.1f}s  ETA={eta/60:.1f}min",
            flush=True,
        )

    suite = summarize_benchmark_suite(tuple(results), required_successes=15)

    test_rmses = [r.test_rmse for r in results if math.isfinite(r.test_rmse)]
    test_rmses_s = sorted(test_rmses)
    n = len(test_rmses_s)

    print()
    print("=" * 72)
    print(f"BENCHMARK POST-TASK3 - {tag}")
    print("=" * 72)
    print(f"  Casos totales        : {total}")
    print(f"  Successes (<=1e-6)    : {suite.successful_cases}")
    print(f"  Avg  test RMSE       : {sum(test_rmses_s)/n:.4f}")
    print(f"  Median test RMSE     : {test_rmses_s[n//2]:.4f}")
    print(f"  RMSE < 0.001         : {sum(1 for r in test_rmses_s if r < 0.001)}")
    print(f"  RMSE < 0.25          : {sum(1 for r in test_rmses_s if r < 0.25)}")
    print(f"  RMSE < 0.50          : {sum(1 for r in test_rmses_s if r < 0.5)}")
    print(f"  RMSE < 1.00          : {sum(1 for r in test_rmses_s if r < 1.0)}")
    print(f"  Min valid_ratio      : {min(r.stability.valid_ratio for r in results):.1f}")
    total_elapsed = time.time() - t_suite_start
    print(f"  Tiempo total         : {total_elapsed/60:.1f} min")
    print("=" * 72)

    print("\nTop-15 casos más cercanos:")
    results_sorted = sorted(results, key=lambda r: r.test_rmse if math.isfinite(r.test_rmse) else 1e9)
    for r in results_sorted[:15]:
        rmse_str = f"{r.test_rmse:.7f}" if math.isfinite(r.test_rmse) else "      inf"
        tick = "*" if r.success else " "
        print(f"  {tick} {r.case_name:22s}  {rmse_str}")

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_name", "success", "train_rmse", "test_rmse",
                    "valid_ratio", "expr", "expected"])
        for r in results:
            w.writerow([
                r.case_name, r.success,
                r.train_rmse, r.test_rmse,
                r.stability.valid_ratio,
                r.compiled_expression.human_readable,
                r.expected_formula or "",
            ])
    print(f"\nCSV guardado en: {OUTPUT_CSV}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pop", type=int, default=200)
    parser.add_argument("--gen", type=int, default=100)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--maxiter", type=int, default=30,
                        help="Iteraciones SciPy para constantes efímeras (0=desactivado)")
    args = parser.parse_args()
    main(args.pop, args.gen, args.depth, args.maxiter)
