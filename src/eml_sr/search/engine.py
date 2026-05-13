"""Baseline genetic search engine for EML-SR."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from itertools import product
from typing import Iterable, Mapping, Sequence

import numpy as np

from eml_sr.ast import ConstantOne, EMLNode, Expression, VariableLeaf
from eml_sr.stabilization import StabilizationStrategy, evaluate_expression
from eml_sr.stabilization.batch import evaluate_expression_numpy
from eml_sr.stabilization.strategies import SoftClippingStrategy


@dataclass(frozen=True, slots=True)
class SearchDataset:
    """Input rows and regression targets for symbolic search."""

    samples: tuple[dict[str, float], ...]
    targets: tuple[float, ...]

    def __post_init__(self) -> None:
        normalized_samples = tuple({key: float(value) for key, value in sample.items()} for sample in self.samples)
        normalized_targets = tuple(float(target) for target in self.targets)
        if not normalized_samples:
            raise ValueError("SearchDataset requires at least one sample.")
        if len(normalized_samples) != len(normalized_targets):
            raise ValueError("SearchDataset samples and targets must have the same length.")

        object.__setattr__(self, "samples", normalized_samples)
        object.__setattr__(self, "targets", normalized_targets)

    @property
    def features(self) -> tuple[str, ...]:
        names: set[str] = set()
        for sample in self.samples:
            names.update(sample.keys())

        return tuple(sorted(names))


@dataclass(frozen=True, slots=True)
class SearchConfig:
    """Configuration for the baseline genetic search loop."""

    variables: tuple[str, ...]
    population_size: int = 200
    generations: int = 100
    max_depth: int = 3
    elite_size: int = 2
    mutation_rate: float = 0.35
    crossover_rate: float = 0.65
    tournament_size: int = 3
    random_seed: int = 0
    macro_seed_ratio: float = 0.2

    def __post_init__(self) -> None:
        normalized_variables = tuple(variable.strip() for variable in self.variables if variable.strip())
        if not normalized_variables:
            raise ValueError("SearchConfig requires at least one variable name.")
        if self.population_size < 2:
            raise ValueError("population_size must be at least 2.")
        if self.generations < 0:
            raise ValueError("generations must be non-negative.")
        if self.max_depth < 0:
            raise ValueError("max_depth must be non-negative.")
        if not 1 <= self.elite_size <= self.population_size:
            raise ValueError("elite_size must be between 1 and population_size.")
        if not 0.0 <= self.mutation_rate <= 1.0:
            raise ValueError("mutation_rate must be between 0 and 1.")
        if not 0.0 <= self.crossover_rate <= 1.0:
            raise ValueError("crossover_rate must be between 0 and 1.")
        if self.tournament_size < 1:
            raise ValueError("tournament_size must be at least 1.")
        if not 0.0 <= self.macro_seed_ratio <= 1.0:
            raise ValueError("macro_seed_ratio must be between 0 and 1.")

        object.__setattr__(self, "variables", normalized_variables)


@dataclass(frozen=True, slots=True)
class AffineTransform:
    """Affine post-transform applied to raw tree outputs before scoring."""

    scale: float = 1.0
    bias: float = 0.0

    def apply(self, value: float) -> float:
        return (self.scale * value) + self.bias


@dataclass(frozen=True, slots=True)
class CandidateScore:
    """Score details for one candidate expression tree."""

    tree: Expression
    predictions: tuple[float, ...]
    affine_transform: AffineTransform
    rmse: float
    stability_penalty: float
    fitness: float
    is_valid: bool
    events: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class GenerationSummary:
    """Best candidate snapshot for one generation."""

    generation: int
    best_fitness: float
    best_rmse: float
    best_penalty: float
    best_serialization: str


@dataclass(frozen=True, slots=True)
class SearchResult:
    """Outcome of a baseline genetic search run."""

    best_candidate: CandidateScore
    history: tuple[GenerationSummary, ...]
    generations_completed: int


def generate_random_tree(
    rng: random.Random,
    variables: Sequence[str],
    max_depth: int,
) -> Expression:
    """Generate a random EML expression within the configured depth budget."""

    if max_depth < 0:
        raise ValueError("max_depth must be non-negative.")
    if max_depth == 0 or rng.random() < 0.4:
        return _random_terminal(rng, variables)

    return EMLNode(
        generate_random_tree(rng, variables, max_depth - 1),
        generate_random_tree(rng, variables, max_depth - 1),
    )


def build_product_macro(left_operand: Expression, right_operand: Expression) -> Expression:
    """Build a product-like EML subtree from two operands."""

    return _macro_exp_like(
        EMLNode(
            _macro_log_like(left_operand),
            _macro_log_like(right_operand),
        )
    )


def crear_macro_producto(nodo_x: Expression, nodo_y: Expression) -> Expression:
    """Crea un subárbol EML ya pre-ensamblado que, por su topología, emula una multiplicación."""
    return build_product_macro(nodo_x, nodo_y)


def build_division_macro(numerator: Expression, denominator: Expression) -> Expression:
    """Build a division-like EML subtree from two operands."""

    return _macro_exp_like(
        EMLNode(
            _macro_log_like(numerator),
            denominator,
        )
    )


def crear_macro_division(nodo_numerador: Expression, nodo_denominador: Expression) -> Expression:
    """Crea un subárbol EML ya pre-ensamblado que, por su topología, emula una división."""
    return build_division_macro(nodo_numerador, nodo_denominador)


def build_macro_seed_library(
    variables: Sequence[str],
    max_depth: int,
) -> tuple[Expression, ...]:
    """Build the deterministic macro library available for generation-0 seeding."""

    variable_terminals: tuple[Expression, ...] = tuple(VariableLeaf(variable) for variable in variables)
    division_numerators: tuple[Expression, ...] = (ConstantOne(), *variable_terminals)
    macro_candidates: dict[str, Expression] = {}

    for left_operand, right_operand in product(variable_terminals, repeat=2):
        product_macro = build_product_macro(left_operand, right_operand)
        if product_macro.depth() <= max_depth:
            macro_candidates.setdefault(product_macro.serialize(), product_macro)

    for left_operand, right_operand in product(division_numerators, variable_terminals):
        if left_operand.serialize() != right_operand.serialize():
            division_macro = build_division_macro(left_operand, right_operand)
            if division_macro.depth() <= max_depth:
                macro_candidates.setdefault(division_macro.serialize(), division_macro)

    return tuple(macro_candidates[key] for key in sorted(macro_candidates))


def initialize_population(
    rng: random.Random,
    config: SearchConfig,
) -> list[Expression]:
    """Create the initial population, preferring deterministic macro seeds first."""

    macro_library = list(build_macro_seed_library(config.variables, config.max_depth))
    macro_seed_count = _resolve_macro_seed_count(
        population_size=config.population_size,
        macro_seed_ratio=config.macro_seed_ratio,
        available_macros=len(macro_library),
    )
    seeded_population: list[Expression] = []

    if macro_seed_count:
        shuffled_macros = list(macro_library)
        rng.shuffle(shuffled_macros)
        for index in range(macro_seed_count):
            seeded_population.append(shuffled_macros[index % len(shuffled_macros)])

    while len(seeded_population) < config.population_size:
        seeded_population.append(generate_random_tree(rng, config.variables, config.max_depth))

    return seeded_population


def score_tree(
    tree: Expression,
    dataset: SearchDataset,
    strategy: StabilizationStrategy,
    affine_transform: AffineTransform | None = None,
    fit_affine: bool = True,
) -> CandidateScore:
    """Score one tree against a dataset under a stabilization strategy."""

    raw_predictions: list[float] = []
    squared_errors: list[float] = []
    events: set[str] = set()
    stability_penalty = 0.0
    is_valid = True

    for sample, target in zip(dataset.samples, dataset.targets, strict=True):
        result = evaluate_expression(tree, sample, strategy)
        prediction = _prediction_to_float(result.value)
        raw_predictions.append(prediction)
        events.update(result.events)
        is_valid = is_valid and result.is_valid

        if math.isfinite(stability_penalty) and math.isfinite(result.penalty):
            stability_penalty += result.penalty
        else:
            stability_penalty = math.inf

    resolved_affine = _fit_affine_transform(raw_predictions, dataset.targets) if fit_affine else affine_transform
    if resolved_affine is None:
        resolved_affine = AffineTransform()

    predictions = tuple(_apply_affine_prediction(prediction, resolved_affine) for prediction in raw_predictions)
    for prediction, target in zip(predictions, dataset.targets, strict=True):
        if not math.isfinite(prediction):
            squared_errors.append(math.inf)
        else:
            squared_errors.append((prediction - target) ** 2)

    rmse = math.sqrt(sum(squared_errors) / len(squared_errors)) if all(math.isfinite(value) for value in squared_errors) else math.inf
    fitness = rmse + stability_penalty if math.isfinite(rmse) and math.isfinite(stability_penalty) else math.inf

    return CandidateScore(
        tree=tree,
        predictions=predictions,
        affine_transform=resolved_affine,
        rmse=rmse,
        stability_penalty=stability_penalty,
        fitness=fitness,
        is_valid=is_valid,
        events=tuple(sorted(events)),
    )


def _dataset_to_numpy(dataset: SearchDataset) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Pre-extract a SearchDataset into contiguous NumPy arrays for batch evaluation."""
    features = dataset.features
    inputs_np = {feat: np.array([sample[feat] for sample in dataset.samples], dtype=float) for feat in features}
    targets_np = np.array(dataset.targets, dtype=float)
    return inputs_np, targets_np


def _fit_affine_numpy(predictions: np.ndarray, targets: np.ndarray) -> AffineTransform:
    """Least-squares affine fit using NumPy array operations."""
    finite_mask = np.isfinite(predictions) & np.isfinite(targets)
    if not finite_mask.any():
        return AffineTransform()

    p = predictions[finite_mask]
    t = targets[finite_mask]
    mean_p = float(p.mean())
    mean_t = float(t.mean())
    var_p = float(((p - mean_p) ** 2).mean())

    if var_p == 0.0:
        return AffineTransform(scale=0.0, bias=mean_t)

    cov = float(((p - mean_p) * (t - mean_t)).mean())
    scale = cov / var_p
    bias = mean_t - scale * mean_p
    return AffineTransform(scale=scale, bias=bias)


def score_tree_numpy(
    tree: Expression,
    inputs_np: dict[str, np.ndarray],
    targets_np: np.ndarray,
    strategy: SoftClippingStrategy,
) -> CandidateScore:
    """Fast vectorized scoring using NumPy batch evaluation.

    Evaluates ``tree`` over all rows in ``inputs_np`` simultaneously then fits
    an affine transform and computes RMSE.  Only ``SoftClippingStrategy`` is
    supported; pass the strategy instance so that its clip limits are honoured.
    """
    raw_predictions = evaluate_expression_numpy(
        tree,
        inputs_np,
        output_limit=strategy.output_limit,
        exp_input_limit=strategy.exp_input_limit,
        positive_limit=strategy.positive_limit,
    )
    affine = _fit_affine_numpy(raw_predictions, targets_np)
    scaled = np.where(
        np.isfinite(raw_predictions),
        affine.scale * raw_predictions + affine.bias,
        np.inf,
    )
    scaled = np.where(np.isfinite(scaled), scaled, np.inf)
    squared_errors = np.where(np.isfinite(scaled), (scaled - targets_np) ** 2, np.inf)
    rmse = float(np.sqrt(squared_errors.mean())) if bool(np.all(np.isfinite(squared_errors))) else math.inf
    fitness = rmse

    return CandidateScore(
        tree=tree,
        predictions=tuple(float(p) for p in scaled),
        affine_transform=affine,
        rmse=rmse,
        stability_penalty=0.0,
        fitness=fitness,
        is_valid=True,
        events=(),
    )


def mutate_tree(
    tree: Expression,
    rng: random.Random,
    variables: Sequence[str],
    max_depth: int,
) -> Expression:
    """Replace one random subtree while preserving the global depth budget."""

    paths = _collect_paths(tree)
    path, _ = rng.choice(paths)
    replacement = generate_random_tree(rng, variables, max_depth=max(0, max_depth - len(path)))
    return _replace_subtree(tree, path, replacement)


def crossover_trees(
    left: Expression,
    right: Expression,
    rng: random.Random,
    max_depth: int,
) -> Expression:
    """Swap one subtree from the donor tree into the receiver tree."""

    left_paths = _collect_paths(left)
    right_paths = _collect_paths(right)
    target_path, _ = rng.choice(left_paths)
    _, donor_subtree = rng.choice(right_paths)
    donor_fitted = _fit_subtree_depth(donor_subtree, max_depth=max(0, max_depth - len(target_path)), rng=rng)
    return _replace_subtree(left, target_path, donor_fitted)


def run_search(
    dataset: SearchDataset,
    config: SearchConfig,
    strategy: StabilizationStrategy,
) -> SearchResult:
    """Run a baseline genetic search loop and return the best discovered tree.

    When ``strategy`` is a ``SoftClippingStrategy`` the evaluation loop uses the
    NumPy-vectorized fast path: the dataset is pre-extracted into contiguous arrays
    once and each tree is scored over all rows in a single recursive NumPy pass.
    All other strategies fall back to the original scalar evaluation loop.
    """
    rng = random.Random(config.random_seed)
    population = initialize_population(rng, config)
    history: list[GenerationSummary] = []
    best_candidate: CandidateScore | None = None

    use_numpy_backend = isinstance(strategy, SoftClippingStrategy)
    inputs_np: dict[str, np.ndarray] | None = None
    targets_np: np.ndarray | None = None
    if use_numpy_backend:
        inputs_np, targets_np = _dataset_to_numpy(dataset)

    for generation in range(config.generations + 1):
        if use_numpy_backend:
            assert inputs_np is not None and targets_np is not None
            scored_population = sorted(
                (score_tree_numpy(tree, inputs_np, targets_np, strategy) for tree in population),
                key=_score_sort_key,
            )
        else:
            scored_population = sorted(
                (score_tree(tree, dataset, strategy) for tree in population),
                key=_score_sort_key,
            )
        generation_best = scored_population[0]
        if best_candidate is None or _score_sort_key(generation_best) < _score_sort_key(best_candidate):
            best_candidate = generation_best

        history.append(
            GenerationSummary(
                generation=generation,
                best_fitness=generation_best.fitness,
                best_rmse=generation_best.rmse,
                best_penalty=generation_best.stability_penalty,
                best_serialization=generation_best.tree.serialize(),
            )
        )
        if generation == config.generations:
            break

        pool_size = max(config.elite_size + 1, config.population_size // 2)
        parent_pool = scored_population[:pool_size]
        next_population: list[Expression] = [candidate.tree for candidate in scored_population[: config.elite_size]]

        while len(next_population) < config.population_size:
            parent_a = _tournament_select(parent_pool, rng, config.tournament_size)
            if rng.random() < config.crossover_rate:
                parent_b = _tournament_select(parent_pool, rng, config.tournament_size)
                child = crossover_trees(parent_a.tree, parent_b.tree, rng, config.max_depth)
            else:
                child = parent_a.tree

            if rng.random() < config.mutation_rate:
                child = mutate_tree(child, rng, config.variables, config.max_depth)

            next_population.append(child)

        population = next_population

    assert best_candidate is not None
    return SearchResult(
        best_candidate=best_candidate,
        history=tuple(history),
        generations_completed=config.generations,
    )


def _random_terminal(rng: random.Random, variables: Sequence[str]) -> Expression:
    options: list[Expression] = [ConstantOne()]
    options.extend(VariableLeaf(variable) for variable in variables)
    return rng.choice(options)


def _macro_log_like(operand: Expression) -> Expression:
    return EMLNode(ConstantOne(), operand)


def _macro_exp_like(operand: Expression) -> Expression:
    return EMLNode(operand, ConstantOne())


def _prediction_to_float(value: float | complex) -> float:
    if isinstance(value, complex):
        return float(value.real)

    return float(value)


def _fit_affine_transform(
    predictions: Sequence[float],
    targets: Sequence[float],
) -> AffineTransform:
    finite_pairs = [
        (float(prediction), float(target))
        for prediction, target in zip(predictions, targets, strict=True)
        if math.isfinite(prediction) and math.isfinite(target)
    ]
    if not finite_pairs:
        return AffineTransform()

    raw_values = [pair[0] for pair in finite_pairs]
    target_values = [pair[1] for pair in finite_pairs]
    mean_prediction = sum(raw_values) / len(raw_values)
    mean_target = sum(target_values) / len(target_values)
    prediction_variance = sum((value - mean_prediction) ** 2 for value in raw_values)

    if prediction_variance == 0.0:
        return AffineTransform(scale=0.0, bias=mean_target)

    covariance = sum(
        (prediction - mean_prediction) * (target - mean_target)
        for prediction, target in finite_pairs
    )
    scale = covariance / prediction_variance
    bias = mean_target - (scale * mean_prediction)
    return AffineTransform(scale=scale, bias=bias)


def _apply_affine_prediction(prediction: float, affine_transform: AffineTransform) -> float:
    if not math.isfinite(prediction):
        return math.inf

    transformed = affine_transform.apply(prediction)
    return transformed if math.isfinite(transformed) else math.inf


def _collect_paths(tree: Expression, path: tuple[str, ...] = ()) -> list[tuple[tuple[str, ...], Expression]]:
    paths = [(path, tree)]
    if isinstance(tree, EMLNode):
        paths.extend(_collect_paths(tree.left, path + ("left",)))
        paths.extend(_collect_paths(tree.right, path + ("right",)))

    return paths


def _replace_subtree(tree: Expression, path: tuple[str, ...], replacement: Expression) -> Expression:
    if not path:
        return replacement
    if not isinstance(tree, EMLNode):
        raise ValueError("Cannot descend into a terminal node.")

    direction = path[0]
    if direction == "left":
        return EMLNode(_replace_subtree(tree.left, path[1:], replacement), tree.right)
    if direction == "right":
        return EMLNode(tree.left, _replace_subtree(tree.right, path[1:], replacement))

    raise ValueError(f"Unknown path direction: {direction}")


def _fit_subtree_depth(tree: Expression, max_depth: int, rng: random.Random) -> Expression:
    if tree.depth() <= max_depth:
        return tree
    if max_depth == 0:
        return _collapse_to_terminal(tree, rng)
    if not isinstance(tree, EMLNode):
        return tree

    return EMLNode(
        _fit_subtree_depth(tree.left, max_depth - 1, rng),
        _fit_subtree_depth(tree.right, max_depth - 1, rng),
    )


def _collapse_to_terminal(tree: Expression, rng: random.Random) -> Expression:
    variables = tree.variables()
    if variables and rng.random() < 0.75:
        return VariableLeaf(rng.choice(variables))

    return ConstantOne()


def _tournament_select(
    candidates: Sequence[CandidateScore],
    rng: random.Random,
    tournament_size: int,
) -> CandidateScore:
    sampled = rng.sample(list(candidates), k=min(tournament_size, len(candidates)))
    return min(sampled, key=_score_sort_key)


def _resolve_macro_seed_count(
    population_size: int,
    macro_seed_ratio: float,
    available_macros: int,
) -> int:
    if macro_seed_ratio == 0.0 or available_macros == 0:
        return 0

    requested = max(1, math.ceil(population_size * macro_seed_ratio))
    return min(population_size, requested)


def _score_sort_key(candidate: CandidateScore) -> tuple[float, float, float, str]:
    return (
        candidate.fitness,
        candidate.rmse,
        candidate.stability_penalty,
        candidate.tree.depth(),
        len(candidate.tree.serialize()),
        candidate.tree.serialize(),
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
