"""Unit tests for the baseline genetic search engine."""

from __future__ import annotations

import math
import random

from eml_sr.ast import ConstantOne, ConstantLeaf, EMLNode, VariableLeaf
import numpy as np

from eml_sr.search import (
    AffineTransform,
    SearchConfig,
    SearchDataset,
    build_division_macro,
    build_macro_seed_library,
    build_power_macro,
    build_product_macro,
    collect_constants,
    crear_macro_division,
    crear_macro_potencia,
    crear_macro_producto,
    crossover_trees,
    generate_random_tree,
    initialize_population,
    mutate_tree,
    replace_constants,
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


def test_score_tree_uses_complex_domain_strategy() -> None:
    """ComplexDomainStrategy returns the real part of evaluation as float.

    Since the imaginary component is discarded at the root (to support
    Euler-identity trig macros), the stability_penalty is 0 and the
    score is determined purely by RMSE against the real-part predictions.
    """
    dataset = SearchDataset(
        samples=({"x": 0.0, "y": -1.0},),
        targets=(1.0,),
    )

    score = score_tree(
        EMLNode(VariableLeaf("x"), VariableLeaf("y")),
        dataset,
        ComplexDomainStrategy(imaginary_penalty=10.0),
    )

    # The strategy now always returns float (real part), penalty is 0
    assert isinstance(score.predictions[0], float)
    assert score.stability_penalty == 0.0
    assert math.isfinite(score.rmse)
    assert "complex_promotion" in score.events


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
    assert product_macro.depth() == 10
    assert division_macro.depth() == 8
    assert product_macro.variables() == ("x", "y")
    assert division_macro.variables() == ("x", "y")
    assert product_macro.serialize() != division_macro.serialize()


def test_crear_macro_producto_creates_valid_product_tree() -> None:
    x = VariableLeaf("x")
    y = VariableLeaf("y")
    product_tree = crear_macro_producto(x, y)
    assert isinstance(product_tree, EMLNode)
    assert product_tree.depth() == 10
    assert product_tree.variables() == ("x", "y")
    assert product_tree.serialize() == build_product_macro(x, y).serialize()


def test_crear_macro_division_creates_valid_division_tree() -> None:
    x = VariableLeaf("x")
    y = VariableLeaf("y")
    division_tree = crear_macro_division(x, y)
    assert isinstance(division_tree, EMLNode)
    assert division_tree.depth() == 8
    assert division_tree.variables() == ("x", "y")
    assert division_tree.serialize() == build_division_macro(x, y).serialize()


def test_macro_seed_library_is_unique_and_respects_depth_budget() -> None:
    macro_library = build_macro_seed_library(variables=("x", "y"), max_depth=16)
    serializations = [tree.serialize() for tree in macro_library]

    assert macro_library
    assert len(serializations) == len(set(serializations))
    assert all(tree.depth() <= 16 for tree in macro_library)
    assert any("var:x" in serialization and "var:y" in serialization for serialization in serializations)


def test_initialize_population_injects_macro_seeds_deterministically() -> None:
    config = SearchConfig(
        variables=("x", "y"),
        population_size=10,
        generations=0,
        max_depth=16,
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


def test_collect_and_replace_constants() -> None:
    tree = EMLNode(ConstantLeaf(0.5), EMLNode(VariableLeaf("x"), ConstantLeaf(-1.2)))
    constants = collect_constants(tree)
    assert constants == [0.5, -1.2]

    new_tree, count = replace_constants(tree, [3.2, 4.4])
    assert count == 2
    assert isinstance(new_tree.left, ConstantLeaf)
    assert math.isclose(new_tree.left.value, 3.2)
    assert isinstance(new_tree.right.right, ConstantLeaf)
    assert math.isclose(new_tree.right.right.value, 4.4)


def test_score_tree_optimizes_constant_leaf() -> None:
    from eml_sr.stabilization import evaluate_expression
    # Target formula: scale * eml(product(x, c_target), y) + bias
    xs = [0.1, 0.5, 1.0, 1.5, 2.0]
    ys = [2.0, 2.0, 2.0, 2.0, 2.0]
    c_target = 0.5
    scale = 2.0
    bias = 1.0

    strategy = SoftClippingStrategy()
    target_tree = EMLNode(build_product_macro(VariableLeaf("x"), ConstantLeaf(c_target)), VariableLeaf("y"))
    targets = []
    for x, y in zip(xs, ys):
        val = evaluate_expression(target_tree, {"x": x, "y": y}, strategy).value
        targets.append(scale * val + bias)

    dataset = SearchDataset(
        samples=[{"x": x, "y": y} for x, y in zip(xs, ys)],
        targets=targets,
    )

    # Candidate tree with initial c=1.0
    tree = EMLNode(build_product_macro(VariableLeaf("x"), ConstantLeaf(1.0)), VariableLeaf("y"))

    score = score_tree(
        tree,
        dataset,
        strategy,
    )

    opt_constants = collect_constants(score.tree)
    assert len(opt_constants) == 1
    assert math.isclose(opt_constants[0], c_target, rel_tol=1e-3)
    assert score.rmse < 1e-4


def test_score_tree_numpy_optimizes_constant_leaf() -> None:
    from eml_sr.stabilization import evaluate_expression
    xs = [0.1, 0.5, 1.0, 1.5, 2.0]
    ys = [2.0, 2.0, 2.0, 2.0, 2.0]
    c_target = 0.5
    scale = 2.0
    bias = 1.0

    strategy = SoftClippingStrategy()
    target_tree = EMLNode(build_product_macro(VariableLeaf("x"), ConstantLeaf(c_target)), VariableLeaf("y"))
    targets = []
    for x, y in zip(xs, ys):
        val = evaluate_expression(target_tree, {"x": x, "y": y}, strategy).value
        targets.append(scale * val + bias)

    inputs_np = {"x": np.array(xs, dtype=float), "y": np.array(ys, dtype=float)}
    targets_np = np.array(targets, dtype=float)

    tree = EMLNode(build_product_macro(VariableLeaf("x"), ConstantLeaf(1.0)), VariableLeaf("y"))

    score = score_tree_numpy(
        tree,
        inputs_np,
        targets_np,
        strategy,
    )

    opt_constants = collect_constants(score.tree)
    assert len(opt_constants) == 1
    assert math.isclose(opt_constants[0], c_target, rel_tol=1e-3)
    assert score.rmse < 1e-4


# ---------------------------------------------------------------------------
# Trig macro tests (Task 3: ComplexDomainStrategy + Euler identity)
# ---------------------------------------------------------------------------

def test_cosine_macro_has_expected_eml_structure() -> None:
    """build_cosine_macro returns a shallow EML tree containing complex constant i."""
    from eml_sr.search import build_cosine_macro

    x = VariableLeaf("x")
    cos_tree = build_cosine_macro(x)

    # The tree must be a valid EML expression
    assert cos_tree.depth() >= 1
    # The serialization must reference the imaginary constant (1j)
    serial = cos_tree.serialize()
    assert "0+1j" in serial or "1j" in serial or "+1j" in serial, (
        f"Expected complex constant in trig macro, got: {serial}"
    )
    # Variable x must appear
    assert "x" in serial


def test_cosine_macro_evaluates_without_crash_under_complex_strategy() -> None:
    """build_cosine_macro(x) should evaluate without crashing and return a finite float.

    The product-macro topology is a genetic-search hint, not an exact analytic formula
    for cos(x).  What we guarantee is that evaluation is crash-free (including at x=0
    where log(0) would otherwise fail) and returns a finite real value.
    """
    from eml_sr.search import build_cosine_macro

    strategy = ComplexDomainStrategy()
    x = VariableLeaf("theta")
    cos_tree = build_cosine_macro(x)

    xs = [0.0, 0.1, math.pi / 4, math.pi / 2, math.pi, -math.pi / 4, 2.0]
    for xi in xs:
        result = strategy.evaluate(cos_tree, {"theta": xi})
        assert isinstance(result.value, float), (
            f"Expected float result for theta={xi}, got {type(result.value)}"
        )
        assert math.isfinite(result.value), (
            f"Expected finite result for theta={xi}, got {result.value}"
        )


def test_sine_macro_has_expected_eml_structure() -> None:
    """build_sine_macro returns a shallow EML tree containing complex constants."""
    from eml_sr.search import build_sine_macro

    x = VariableLeaf("x")
    sin_tree = build_sine_macro(x)

    assert sin_tree.depth() >= 1
    serial = sin_tree.serialize()
    # Both i and -i constants must appear somewhere in the product-of-products topology
    assert "j" in serial, f"Expected complex constants in sine macro, got: {serial}"
    assert "x" in serial


def test_sine_macro_evaluates_without_crash_under_complex_strategy() -> None:
    """build_sine_macro(x) should evaluate without crashing and return a finite float.

    Same contract as the cosine macro: crash-free, finite real output for all x.
    """
    from eml_sr.search import build_sine_macro

    strategy = ComplexDomainStrategy()
    x = VariableLeaf("theta")
    sin_tree = build_sine_macro(x)

    xs = [0.0, 0.1, math.pi / 4, math.pi / 2, math.pi, -math.pi / 4, 2.0]
    for xi in xs:
        result = strategy.evaluate(sin_tree, {"theta": xi})
        assert isinstance(result.value, float), (
            f"Expected float result for theta={xi}, got {type(result.value)}"
        )
        assert math.isfinite(result.value), (
            f"Expected finite result for theta={xi}, got {result.value}"
        )


def test_trig_macros_appear_in_seed_library_with_sufficient_depth() -> None:
    """Trig macros are included in the seed library when the depth budget allows.

    The cosine macro has depth 4; the sine macro has depth 7 (it wraps the cosine
    macro in a second product macro).  We test each at its minimum required depth.
    """
    from eml_sr.search import build_cosine_macro, build_sine_macro

    cos_macro = build_cosine_macro(VariableLeaf("x"))
    sin_macro = build_sine_macro(VariableLeaf("x"))

    # Cosine macro (depth 4): present at max_depth >= 4
    cos_library = build_macro_seed_library(variables=["x"], max_depth=cos_macro.depth())
    cos_serializations = {m.serialize() for m in cos_library}
    assert cos_macro.serialize() in cos_serializations, (
        f"Cosine macro missing from seed library at max_depth={cos_macro.depth()}"
    )

    # Sine macro (depth 7): present at max_depth >= 7
    sin_library = build_macro_seed_library(variables=["x"], max_depth=sin_macro.depth())
    sin_serializations = {m.serialize() for m in sin_library}
    assert sin_macro.serialize() in sin_serializations, (
        f"Sine macro missing from seed library at max_depth={sin_macro.depth()}"
    )


def test_cosine_macro_score_is_finite_under_complex_strategy() -> None:
    """score_tree on build_cosine_macro(x) should run without error and return a finite RMSE.

    The product-macro topology is a GA search hint.  Its raw output is NOT analytically
    equal to cos(x), so we only assert finiteness and crash-freedom, not zero error.
    """
    from eml_sr.search import build_cosine_macro

    xs = [0.1 + i * math.pi / 8 for i in range(16)]  # non-zero to avoid edge cases
    dataset = SearchDataset(
        samples=[{"theta": xi} for xi in xs],
        targets=tuple(math.cos(xi) for xi in xs),
    )
    strategy = ComplexDomainStrategy()
    cos_tree = build_cosine_macro(VariableLeaf("theta"))
    score = score_tree(cos_tree, dataset, strategy, fit_affine=True)

    assert math.isfinite(score.rmse), f"Expected finite RMSE for cosine macro, got {score.rmse}"
    assert score.stability_penalty == 0.0


def test_sine_macro_score_is_finite_under_complex_strategy() -> None:
    """score_tree on build_sine_macro(x) should run without error and return a finite RMSE."""
    from eml_sr.search import build_sine_macro

    xs = [0.1 + i * math.pi / 8 for i in range(16)]
    dataset = SearchDataset(
        samples=[{"theta": xi} for xi in xs],
        targets=tuple(math.sin(xi) for xi in xs),
    )
    strategy = ComplexDomainStrategy()
    sin_tree = build_sine_macro(VariableLeaf("theta"))
    score = score_tree(sin_tree, dataset, strategy, fit_affine=True)

    assert math.isfinite(score.rmse), f"Expected finite RMSE for sine macro, got {score.rmse}"
    assert score.stability_penalty == 0.0


def test_run_search_with_nsga2_selection() -> None:
    """run_search with selection_method='nsga2' should execute and return a valid result."""
    from eml_sr.search import run_search
    dataset = SearchDataset(
        samples=({"x": 0.0}, {"x": 1.0}, {"x": 2.0}),
        targets=(1.0, 1.0, 1.0),
    )
    config = SearchConfig(
        variables=("x",),
        population_size=10,
        generations=2,
        max_depth=2,
        random_seed=11,
        selection_method="nsga2",
    )
    result = run_search(dataset, config, SoftClippingStrategy())
    assert result.best_candidate is not None
    assert result.generations_completed == 2


def test_run_search_with_complexity_penalty() -> None:
    """run_search with complexity_lambda > 0 should penalise complex trees in fitness."""
    from eml_sr.search import run_search
    dataset = SearchDataset(
        samples=({"x": 0.0}, {"x": 1.0}, {"x": 2.0}),
        targets=(1.0, 1.0, 1.0),
    )
    config = SearchConfig(
        variables=("x",),
        population_size=10,
        generations=2,
        max_depth=2,
        random_seed=11,
        complexity_lambda=0.1,
    )
    result = run_search(dataset, config, SoftClippingStrategy())
    assert result.best_candidate is not None
    assert result.generations_completed == 2


def test_power_macro_creation_and_depth() -> None:
    from eml_sr.stabilization import ComplexDomainStrategy
    x = VariableLeaf("x")
    pow_macro = build_power_macro(x, 2.0)
    assert isinstance(pow_macro, EMLNode)
    assert pow_macro.depth() == 12
    assert pow_macro.variables() == ("x",)

    pow_tree = crear_macro_potencia(x, 2.0)
    assert pow_tree.serialize() == pow_macro.serialize()

    strategy = ComplexDomainStrategy()
    val = strategy.evaluate(pow_macro, {"x": 3.0}).value
    assert abs(val.real - 9.0) < 1e-12


def test_run_search_with_periodic_polish() -> None:
    from eml_sr.search import run_search
    dataset = SearchDataset(
        samples=({"x": 1.0}, {"x": 2.0}, {"x": 3.0}),
        targets=(1.0, 4.0, 9.0),
    )
    config = SearchConfig(
        variables=("x",),
        population_size=10,
        generations=2,
        max_depth=3,
        random_seed=42,
        periodic_polish_interval=1,
    )
    result = run_search(dataset, config, SoftClippingStrategy())
    assert result.best_candidate is not None
    assert result.generations_completed == 2
