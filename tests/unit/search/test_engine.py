"""Unit tests for the baseline genetic search engine."""

from __future__ import annotations

import math
import random

from eml_sr.ast import EMLNode, VariableLeaf
from eml_sr.search import (
    AffineTransform,
    SearchConfig,
    SearchDataset,
    crossover_trees,
    generate_random_tree,
    mutate_tree,
    run_search,
    score_tree,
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
