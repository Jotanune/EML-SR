"""Unit tests for the baseline genetic search engine."""

from __future__ import annotations

import math
import random

from eml_sr.ast import ConstantOne, EMLNode, VariableLeaf
import numpy as np

from eml_sr.search import (
    AffineTransform,
    SearchConfig,
    SearchDataset,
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
from eml_sr.stabilization import ComplexDomainStrategy, SoftClippingStrategy


def test_random_tree_generation_is_reproducible_and_bounded() -> None:
    rng_a = random.Random(7)
    rng_b = random.Random(7)

    tree_a = generate_random_tree(rng_a, variables=("x", "y"), max_depth=3)
    tree_b = generate_random_tree(rng_b, variables=("x", "y"), max_depth=3)

    assert tree_a.serialize() == tree_b.serialize()
    assert tree_a.depth() <= 3
    assert set(tree_a.variables()).issubset({"x", "y"})


def test_score_tree_separates_rmse_from_stability_penalty() -> None:
    dataset = SearchDataset(
        samples=({"x": 0.0, "y": -1.0},),
        targets=(1.0,),
    )

    score = score_tree(
        EMLNode(VariableLeaf("x"), VariableLeaf("y")),
        dataset,
        ComplexDomainStrategy(imaginary_penalty=10.0),
    )

    assert math.isclose(score.rmse, 0.0)
    assert score.stability_penalty > 0.0
    assert math.isclose(score.fitness, score.stability_penalty)


def test_mutation_and_crossover_preserve_depth_budget() -> None:
    rng = random.Random(5)
    left = EMLNode(VariableLeaf("x"), EMLNode(VariableLeaf("y"), VariableLeaf("x")))
    right = EMLNode(VariableLeaf("y"), VariableLeaf("x"))

    mutated = mutate_tree(left, rng, variables=("x", "y"), max_depth=2)
    crossed = crossover_trees(left, right, rng, max_depth=2)

    assert mutated.depth() <= 2
    assert crossed.depth() <= 2


def test_macro_builders_create_structured_eml_subtrees() -> None:
    product_macro = build_product_macro(VariableLeaf("x"), VariableLeaf("y"))
    division_macro = build_division_macro(VariableLeaf("x"), VariableLeaf("y"))

    assert isinstance(product_macro, EMLNode)
    assert isinstance(division_macro, EMLNode)
    assert product_macro.depth() == 3
    assert division_macro.depth() == 3
    assert product_macro.variables() == ("x", "y")
    assert division_macro.variables() == ("x", "y")
    assert product_macro.serialize() != division_macro.serialize()


def test_crear_macro_producto_creates_valid_product_tree() -> None:
    x = VariableLeaf("x")
    y = VariableLeaf("y")
    product_tree = crear_macro_producto(x, y)
    assert isinstance(product_tree, EMLNode)
    assert product_tree.depth() == 3
    assert product_tree.variables() == ("x", "y")
    assert product_tree.serialize() == build_product_macro(x, y).serialize()


def test_crear_macro_division_creates_valid_division_tree() -> None:
    x = VariableLeaf("x")
    y = VariableLeaf("y")
    division_tree = crear_macro_division(x, y)
    assert isinstance(division_tree, EMLNode)
    assert division_tree.depth() == 3
    assert division_tree.variables() == ("x", "y")
    assert division_tree.serialize() == build_division_macro(x, y).serialize()


def test_macro_seed_library_is_unique_and_respects_depth_budget() -> None:
    macro_library = build_macro_seed_library(variables=("x", "y"), max_depth=3)
    serializations = [tree.serialize() for tree in macro_library]

    assert macro_library
    assert len(serializations) == len(set(serializations))
    assert all(tree.depth() <= 3 for tree in macro_library)
    assert any("var:x" in serialization and "var:y" in serialization for serialization in serializations)


def test_initialize_population_injects_macro_seeds_deterministically() -> None:
    config = SearchConfig(
        variables=("x", "y"),
        population_size=10,
        generations=0,
        max_depth=3,
        random_seed=13,
    )
    macro_serializations = {
        tree.serialize()
        for tree in build_macro_seed_library(config.variables, config.max_depth)
    }

    population_a = initialize_population(random.Random(13), config)
    population_b = initialize_population(random.Random(13), config)

    assert len(population_a) == config.population_size
    assert [tree.serialize() for tree in population_a] == [tree.serialize() for tree in population_b]
    assert all(tree.serialize() in macro_serializations for tree in population_a[:2])


def test_score_tree_fits_affine_transform_for_linear_rescaling() -> None:
    dataset = SearchDataset(
        samples=({"x": 0.0}, {"x": 1.0}, {"x": 2.0}),
        targets=(3.0, 5.0, 7.0),
    )

    score = score_tree(
        VariableLeaf("x"),
        dataset,
        SoftClippingStrategy(),
    )

    assert score.predictions == (3.0, 5.0, 7.0)
    assert math.isclose(score.affine_transform.scale, 2.0)
    assert math.isclose(score.affine_transform.bias, 3.0)
    assert math.isclose(score.rmse, 0.0)
    assert math.isclose(score.fitness, 0.0)


def test_score_tree_can_apply_precomputed_affine_transform() -> None:
    dataset = SearchDataset(
        samples=({"x": 3.0}, {"x": 4.0}),
        targets=(0.0, 0.0),
    )

    score = score_tree(
        VariableLeaf("x"),
        dataset,
        SoftClippingStrategy(),
        affine_transform=AffineTransform(scale=2.0, bias=3.0),
        fit_affine=False,
    )

    assert score.predictions == (9.0, 11.0)
    assert score.affine_transform == AffineTransform(scale=2.0, bias=3.0)
    assert math.isclose(score.rmse, math.sqrt((81.0 + 121.0) / 2.0))


def test_run_search_is_reproducible_and_non_regressive() -> None:
    dataset = SearchDataset(
        samples=({"x": 0.0}, {"x": 1.0}, {"x": 2.0}),
        targets=(1.0, 1.0, 1.0),
    )
    config = SearchConfig(
        variables=("x",),
        population_size=18,
        generations=4,
        max_depth=2,
        random_seed=11,
    )

    result_a = run_search(dataset, config, SoftClippingStrategy())
    result_b = run_search(dataset, config, SoftClippingStrategy())

    assert result_a.best_candidate.tree.serialize() == result_b.best_candidate.tree.serialize()
    assert result_a.history == result_b.history
    assert result_a.history[-1].best_fitness <= result_a.history[0].best_fitness


# ---------------------------------------------------------------------------
# NumPy vectorized fast path
# ---------------------------------------------------------------------------


def test_score_tree_numpy_matches_scalar_rmse_on_soft_clipping() -> None:
    """score_tree_numpy must agree with scalar score_tree RMSE to high precision."""
    dataset = SearchDataset(
        samples=[{"x": float(i)} for i in range(10)],
        targets=[float(i) * 2.0 for i in range(10)],
    )
    tree = EMLNode(VariableLeaf("x"), ConstantOne())
    strategy = SoftClippingStrategy()

    scalar_score = score_tree(tree, dataset, strategy)
    inputs_np = {"x": np.array([float(i) for i in range(10)])}
    targets_np = np.array([float(i) * 2.0 for i in range(10)])
    numpy_score = score_tree_numpy(tree, inputs_np, targets_np, strategy)

    assert math.isclose(scalar_score.rmse, numpy_score.rmse, rel_tol=1e-6)
    assert numpy_score.is_valid
    assert math.isfinite(numpy_score.rmse)


def test_score_tree_numpy_affine_transform_matches_scalar() -> None:
    """Affine fit from numpy path must match scalar path."""
    dataset = SearchDataset(
        samples=({"x": 0.0}, {"x": 1.0}, {"x": 2.0}),
        targets=(3.0, 5.0, 7.0),
    )
    tree = VariableLeaf("x")
    strategy = SoftClippingStrategy()

    inputs_np = {"x": np.array([0.0, 1.0, 2.0])}
    targets_np = np.array([3.0, 5.0, 7.0])
    numpy_score = score_tree_numpy(tree, inputs_np, targets_np, strategy)

    assert math.isclose(numpy_score.affine_transform.scale, 2.0, rel_tol=1e-6)
    assert math.isclose(numpy_score.affine_transform.bias, 3.0, rel_tol=1e-6)
    assert math.isclose(numpy_score.rmse, 0.0, abs_tol=1e-10)


def test_run_search_with_numpy_backend_produces_finite_result() -> None:
    """run_search must converge to a finite RMSE using the numpy fast path."""
    dataset = SearchDataset(
        samples=[{"x": float(i)} for i in range(20)],
        targets=[float(i) * 2.0 for i in range(20)],
    )
    config = SearchConfig(variables=("x",), population_size=16, generations=5, random_seed=42)
    result = run_search(dataset, config, SoftClippingStrategy())

    assert result.best_candidate.is_valid
    assert math.isfinite(result.best_candidate.rmse)
    assert result.best_candidate.rmse < 1e6
