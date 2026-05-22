"""Baseline genetic search engine for EML-SR."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from itertools import product
from typing import Iterable, Mapping, Sequence

import numpy as np
import scipy.optimize

from eml_sr.ast import ConstantOne, ConstantLeaf, EMLNode, Expression, VariableLeaf
from eml_sr.stabilization import (
    StabilizationStrategy,
    evaluate_expression,
    ComplexDomainStrategy,
)
from eml_sr.stabilization.batch import evaluate_expression_numpy
from eml_sr.stabilization import evaluate_expression_jax
from eml_sr.stabilization.strategies import SoftClippingStrategy
from eml_sr.search.dimensions import propagate_dimensions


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
    selection_method: str = "standard"
    complexity_lambda: float = 0.0
    periodic_polish_interval: int = 0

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
        if self.selection_method not in ("standard", "nsga2"):
            raise ValueError("selection_method must be either 'standard' or 'nsga2'.")
        if self.complexity_lambda < 0.0:
            raise ValueError("complexity_lambda must be non-negative.")
        if self.periodic_polish_interval < 0:
            raise ValueError("periodic_polish_interval must be non-negative.")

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
    dim_error: int = 0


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


def _eml_exp(z: Expression) -> Expression:
    return EMLNode(z, ConstantOne())


def _eml_log(z: Expression) -> Expression:
    return EMLNode(ConstantOne(), _eml_exp(EMLNode(ConstantOne(), z)))


def _eml_zero() -> Expression:
    return _eml_log(ConstantOne())


def _eml_sub(a: Expression, b: Expression) -> Expression:
    return EMLNode(_eml_log(a), _eml_exp(b))


def _eml_neg(z: Expression) -> Expression:
    return _eml_sub(_eml_zero(), z)


def _eml_add(a: Expression, b: Expression) -> Expression:
    return _eml_sub(a, _eml_neg(b))


def _eml_inv(z: Expression) -> Expression:
    return _eml_exp(_eml_neg(_eml_log(z)))


def build_product_macro(left_operand: Expression, right_operand: Expression) -> Expression:
    """Build a mathematically exact product EML subtree from two operands."""
    return _eml_exp(_eml_add(_eml_log(left_operand), _eml_log(right_operand)))


def crear_macro_producto(nodo_x: Expression, nodo_y: Expression) -> Expression:
    """Crea un subárbol EML ya pre-ensamblado que, por su topología, emula una multiplicación."""
    return build_product_macro(nodo_x, nodo_y)


def build_division_macro(numerator: Expression, denominator: Expression) -> Expression:
    """Build a mathematically exact division EML subtree from two operands."""
    return _eml_exp(EMLNode(_eml_log(_eml_log(numerator)), denominator))


def crear_macro_division(nodo_numerador: Expression, nodo_denominador: Expression) -> Expression:
    """Crea un subárbol EML ya pre-ensamblado que, por su topología, emula una división."""
    return build_division_macro(nodo_numerador, nodo_denominador)


def build_cosine_macro(argument: Expression) -> Expression:
    """Build an EML subtree that evaluates to cos(argument) under ComplexDomainStrategy.

    Topology: eml(i·argument, 1) = e^{i·argument} − ln(1) = e^{i·argument}.
    Under ComplexDomainStrategy, the root output is complex; the real part equals
    cos(argument) exactly via Euler's identity (Re(e^{ix}) = cos x).
    """
    i_node = ConstantLeaf(1j)  # imaginary unit
    i_times_arg = build_product_macro(i_node, argument)  # topology: i·argument
    return _eml_exp(i_times_arg)  # eml(i·arg, 1) = e^{i·arg}


def crear_macro_coseno(nodo_argumento: Expression) -> Expression:
    """Crea un subárbol EML que bajo ComplexDomainStrategy evalúa como cos(argumento)."""
    return build_cosine_macro(nodo_argumento)


def build_sine_macro(argument: Expression) -> Expression:
    """Build an EML subtree that evaluates to sin(argument) under ComplexDomainStrategy.

    Identity: sin(x) = Re(−i · e^{ix}).
    Topology: product_macro(−i, eml(i·argument, 1)).
    Under ComplexDomainStrategy, the real part of the root equals sin(argument).
    """
    cos_tree = build_cosine_macro(argument)  # evaluates to e^{i·argument}
    neg_i_node = ConstantLeaf(-1j)  # −i
    return build_product_macro(neg_i_node, cos_tree)  # Re(−i · e^{ix}) = sin(x)


def crear_macro_seno(nodo_argumento: Expression) -> Expression:
    """Crea un subárbol EML que bajo ComplexDomainStrategy evalúa como sin(argumento)."""
    return build_sine_macro(nodo_argumento)


def build_power_macro(base: Expression, exponent: float) -> Expression:
    """Build a mathematically exact power EML subtree (base^exponent)."""
    return _eml_exp(build_product_macro(ConstantLeaf(exponent), _eml_log(base)))


def crear_macro_potencia(nodo_base: Expression, exponente: float) -> Expression:
    """Crea un subárbol EML que bajo ComplexDomainStrategy evalúa como base^exponente."""
    return build_power_macro(nodo_base, exponente)


def build_offset_macro(variable: Expression, offset: float) -> Expression:
    """Build an offset macro subtree: variable + offset (or variable - offset if negative)."""
    if offset < 0:
        return _eml_sub(variable, ConstantLeaf(abs(offset)))
    else:
        return _eml_add(variable, ConstantLeaf(offset))


def crear_macro_offset(nodo_variable: Expression, offset: float) -> Expression:
    """Crea un subárbol EML que evalúa como variable + offset."""
    return build_offset_macro(nodo_variable, offset)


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

    # Trig and physical exact macros — only included when at least one variable is present and the
    # depth budget allows the extra nesting.
    for var_terminal in variable_terminals:
        # x^2
        x_sq = build_product_macro(var_terminal, var_terminal)
        if x_sq.depth() <= max_depth:
            macro_candidates.setdefault(x_sq.serialize(), x_sq)

        # x^2 (native power)
        x_sq_power = build_power_macro(var_terminal, 2.0)
        if x_sq_power.depth() <= max_depth:
            macro_candidates.setdefault(x_sq_power.serialize(), x_sq_power)

        # sqrt(x)
        x_sqrt_power = build_power_macro(var_terminal, 0.5)
        if x_sqrt_power.depth() <= max_depth:
            macro_candidates.setdefault(x_sqrt_power.serialize(), x_sqrt_power)

        # 1/x
        x_inv = _eml_inv(var_terminal)
        if x_inv.depth() <= max_depth:
            macro_candidates.setdefault(x_inv.serialize(), x_inv)

        # exp(-0.5 * x^2)
        gaussian = _eml_exp(_eml_neg(build_product_macro(ConstantLeaf(0.5), x_sq)))
        if gaussian.depth() <= max_depth:
            macro_candidates.setdefault(gaussian.serialize(), gaussian)

        cosine_macro = build_cosine_macro(var_terminal)
        if cosine_macro.depth() <= max_depth:
            macro_candidates.setdefault(cosine_macro.serialize(), cosine_macro)
        sine_macro = build_sine_macro(var_terminal)
        if sine_macro.depth() <= max_depth:
            macro_candidates.setdefault(sine_macro.serialize(), sine_macro)

        # Offsets
        offset_add = build_offset_macro(var_terminal, 1.0)
        if offset_add.depth() <= max_depth:
            macro_candidates.setdefault(offset_add.serialize(), offset_add)
        offset_sub = build_offset_macro(var_terminal, -1.0)
        if offset_sub.depth() <= max_depth:
            macro_candidates.setdefault(offset_sub.serialize(), offset_sub)
        offset_inv = _eml_sub(ConstantLeaf(1.0), var_terminal)
        if offset_inv.depth() <= max_depth:
            macro_candidates.setdefault(offset_inv.serialize(), offset_inv)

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


def collect_constants(tree: Expression) -> list[float]:
    """Collect the float values of all real-valued ConstantLeaf nodes in a depth-first traversal.

    Complex-valued ConstantLeaf nodes (e.g. the imaginary unit ``1j`` used by trig
    macros) are structural and are excluded from optimisation.
    """
    if isinstance(tree, ConstantLeaf):
        if isinstance(tree.value, complex):
            return []  # Structural complex constant -- not optimisable
        return [float(tree.value)]
    if isinstance(tree, EMLNode):
        return collect_constants(tree.left) + collect_constants(tree.right)
    return []


def replace_constants(
    tree: Expression,
    values: Sequence[float],
    index: int = 0,
) -> tuple[Expression, int]:
    """Replace all real-valued ConstantLeaf nodes with values from a sequence.

    Complex-valued ConstantLeaf nodes are skipped and returned unchanged.
    """
    if isinstance(tree, ConstantLeaf):
        if isinstance(tree.value, complex):
            return tree, index  # Structural -- do not replace
        return ConstantLeaf(values[index]), index + 1
    if isinstance(tree, EMLNode):
        left_new, index = replace_constants(tree.left, values, index)
        right_new, index = replace_constants(tree.right, values, index)
        return EMLNode(left_new, right_new), index
    return tree, index


def score_tree(
    tree: Expression,
    dataset: SearchDataset,
    strategy: StabilizationStrategy,
    affine_transform: AffineTransform | None = None,
    fit_affine: bool = True,
    var_dims: dict[str, np.ndarray] | None = None,
    dim_penalty_lambda: float = 10.0,
) -> CandidateScore:
    """Score one tree against a dataset under a stabilization strategy, optimizing constants if present."""
    from eml_sr.search.dimensions import get_dimensional_error
    dim_error = get_dimensional_error(tree, var_dims) if var_dims is not None else 0

    initial_constants = collect_constants(tree)
    if initial_constants:
        def objective(params):
            candidate_tree, _ = replace_constants(tree, params)
            score = _score_tree_without_optimization(
                candidate_tree, dataset, strategy, affine_transform, fit_affine
            )
            return score.rmse if math.isfinite(score.rmse) else 1e9

        opt_res = scipy.optimize.minimize(
            objective,
            x0=np.array(initial_constants, dtype=float),
            method="Nelder-Mead",
            options={"maxiter": 30},
        )
        optimized_tree, _ = replace_constants(tree, opt_res.x)
        base_score = _score_tree_without_optimization(
            optimized_tree, dataset, strategy, affine_transform, fit_affine
        )
    else:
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


def _score_tree_without_optimization(
    tree: Expression,
    dataset: SearchDataset,
    strategy: StabilizationStrategy,
    affine_transform: AffineTransform | None = None,
    fit_affine: bool = True,
) -> CandidateScore:
    """Internal helper to score one tree without running constant optimization."""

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
        if not math.isfinite(prediction) or not math.isfinite(target):
            squared_errors.append(math.inf)
        else:
            diff = prediction - target
            if abs(diff) > 1e150:
                squared_errors.append(math.inf)
            else:
                squared_errors.append(diff ** 2)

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
    finite_mask = np.isfinite(predictions) & np.isfinite(targets) & (np.abs(predictions) < 1e50)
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
    var_dims: dict[str, np.ndarray] | None = None,
    dim_penalty_lambda: float = 10.0,
) -> CandidateScore:
    """Fast vectorized scoring using NumPy batch evaluation, optimizing constants if present."""
    from eml_sr.search.dimensions import get_dimensional_error
    dim_error = get_dimensional_error(tree, var_dims) if var_dims is not None else 0

    initial_constants = collect_constants(tree)
    if initial_constants:
        def objective(params):
            candidate_tree, _ = replace_constants(tree, params)
            score = _score_tree_numpy_without_optimization(
                candidate_tree, inputs_np, targets_np, strategy
            )
            return score.rmse if math.isfinite(score.rmse) else 1e9

        opt_res = scipy.optimize.minimize(
            objective,
            x0=np.array(initial_constants, dtype=float),
            method="Nelder-Mead",
            options={"maxiter": 30},
        )
        optimized_tree, _ = replace_constants(tree, opt_res.x)
        base_score = _score_tree_numpy_without_optimization(
            optimized_tree, inputs_np, targets_np, strategy
        )
    else:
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


def _score_tree_numpy_without_optimization(
    tree: Expression,
    inputs_np: dict[str, np.ndarray],
    targets_np: np.ndarray,
    strategy: SoftClippingStrategy,
) -> CandidateScore:
    """Internal helper to score one tree via NumPy without running constant optimization."""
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
    diff = scaled - targets_np
    diff_clipped = np.clip(diff, -1e50, 1e50)
    squared_errors = np.where(np.isfinite(scaled), diff_clipped ** 2, np.inf)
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


def _dataset_to_jax(dataset: SearchDataset) -> tuple[dict[str, jnp.ndarray], jnp.ndarray]:
    """Helper to convert a SearchDataset to JAX jnp.ndarray dict and target array."""
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    keys = list(dataset.samples[0].keys())
    inputs = {k: jnp.array([s[k] for s in dataset.samples], dtype=jnp.float64) for k in keys}
    targets = jnp.array(dataset.targets, dtype=jnp.float64)
    return inputs, targets


def polish_tree_jax(
    tree: Expression,
    dataset: SearchDataset,
    strategy: StabilizationStrategy,
    affine_transform: AffineTransform,
    fit_affine: bool = True,
    maxiter: int = 150,
) -> CandidateScore:
    """Run a high-precision constant polish using JAX autograd and L-BFGS-B on CPU/GPU."""
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    initial_constants = collect_constants(tree)
    num_consts = len(initial_constants)

    inputs_jax, targets_jax = _dataset_to_jax(dataset)
    use_clipping = not isinstance(strategy, ComplexDomainStrategy)

    initial_params = list(initial_constants)
    initial_params.append(float(affine_transform.scale))
    initial_params.append(float(affine_transform.bias))
    initial_params_arr = jnp.array(initial_params, dtype=jnp.float64)

    def objective(params):
        tree_consts = params[:num_consts]
        scale = params[num_consts]
        bias = params[num_consts + 1]

        predictions = evaluate_expression_jax(
            tree,
            inputs_jax,
            tree_consts,
            use_clipping=use_clipping,
        )

        if not use_clipping:
            real_predictions = jnp.real(scale * predictions + bias)
        else:
            real_predictions = scale * predictions + bias

        diff = real_predictions - targets_jax
        rmse = jnp.sqrt(jnp.mean(diff ** 2))
        return jnp.where(jnp.isnan(rmse) | ~jnp.isfinite(rmse), 1e9, rmse)

    val_and_grad_fn = jax.value_and_grad(objective)
    jit_val_and_grad = jax.jit(val_and_grad_fn)

    def scipy_objective(params_np):
        params_jax = jnp.array(params_np, dtype=jnp.float64)
        val, grad = jit_val_and_grad(params_jax)
        return float(val), np.array(grad, dtype=np.float64)

    opt_res = scipy.optimize.minimize(
        fun=scipy_objective,
        x0=np.array(initial_params, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": maxiter, "ftol": 1e-12, "gtol": 1e-12},
    )

    opt_params = opt_res.x
    opt_tree_consts = opt_params[:num_consts]
    opt_scale = float(opt_params[num_consts])
    opt_bias = float(opt_params[num_consts + 1])

    polished_tree, _ = replace_constants(tree, opt_tree_consts)
    polished_affine = AffineTransform(scale=opt_scale, bias=opt_bias)

    return _score_tree_without_optimization(
        polished_tree, dataset, strategy, polished_affine, fit_affine=False
    )


def polish_tree_numpy(
    tree: Expression,
    dataset: SearchDataset,
    strategy: StabilizationStrategy,
    affine_transform: AffineTransform,
    fit_affine: bool = True,
    maxiter: int = 15,
) -> CandidateScore:
    """Run constant polish using standard NumPy/scalar evaluation and L-BFGS-B (finite differences)."""
    initial_constants = collect_constants(tree)
    if not initial_constants:
        return _score_tree_without_optimization(tree, dataset, strategy, affine_transform, fit_affine)

    def objective(params):
        candidate_tree, _ = replace_constants(tree, params)
        score = _score_tree_without_optimization(
            candidate_tree, dataset, strategy, affine_transform, fit_affine
        )
        return score.rmse if math.isfinite(score.rmse) else 1e9

    opt_res = scipy.optimize.minimize(
        objective,
        x0=np.array(initial_constants, dtype=float),
        method="L-BFGS-B",
        options={"maxiter": maxiter, "ftol": 1e-5, "gtol": 1e-5},
    )

    polished_tree, _ = replace_constants(tree, opt_res.x)
    return _score_tree_without_optimization(
        polished_tree, dataset, strategy, affine_transform, fit_affine
    )


def polish_candidate(
    candidate: CandidateScore,
    dataset: SearchDataset,
    strategy: StabilizationStrategy,
    maxiter: int = 15,
    method: str = "L-BFGS-B",
) -> CandidateScore:
    """Polish a candidate's constants during search using fast NumPy optimization."""
    return polish_tree_numpy(
        candidate.tree,
        dataset,
        strategy,
        candidate.affine_transform,
        fit_affine=True,
        maxiter=maxiter,
    )


def run_search(
    dataset: SearchDataset,
    config: SearchConfig,
    strategy: StabilizationStrategy,
    var_dims: dict[str, np.ndarray] | None = None,
) -> SearchResult:
    """Run a genetic search loop and return the best discovered tree.

    Supports 'standard' selection or 'nsga2' diversity-preservation Pareto selection.
    Optional complexity penalty is applied to fitness if config.complexity_lambda > 0.0.
    """
    import dataclasses
    rng = random.Random(config.random_seed)
    history: list[GenerationSummary] = []
    best_candidate: CandidateScore | None = None

    use_numpy_backend = isinstance(strategy, SoftClippingStrategy)
    inputs_np: dict[str, np.ndarray] | None = None
    targets_np: np.ndarray | None = None
    if use_numpy_backend:
        inputs_np, targets_np = _dataset_to_numpy(dataset)

    # 1. Initialize and score initial generation 0
    population = initialize_population(rng, config)
    if use_numpy_backend:
        assert inputs_np is not None and targets_np is not None
        scored_parents = [score_tree_numpy(tree, inputs_np, targets_np, strategy, var_dims=var_dims, dim_penalty_lambda=0.0) for tree in population]
    else:
        scored_parents = [score_tree(tree, dataset, strategy, var_dims=var_dims, dim_penalty_lambda=0.0) for tree in population]

    if config.complexity_lambda > 0.0:
        scored_parents = [
            dataclasses.replace(c, fitness=c.fitness + config.complexity_lambda * get_node_count(c.tree))
            if math.isfinite(c.fitness) else c
            for c in scored_parents
        ]

    scored_parents_sorted = sorted(scored_parents, key=_score_sort_key)
    generation_best = scored_parents_sorted[0]
    best_candidate = generation_best

    history.append(
        GenerationSummary(
            generation=0,
            best_fitness=generation_best.fitness,
            best_rmse=generation_best.rmse,
            best_penalty=generation_best.stability_penalty,
            best_serialization=generation_best.tree.serialize(),
        )
    )

    if config.generations > 0:
        # Form initial offspring Q_0
        if config.selection_method == "nsga2":
            parent_metrics = assign_nsga2_metrics(scored_parents)
        else:
            pool_size = max(config.elite_size + 1, config.population_size // 2)
            parent_pool = scored_parents_sorted[:pool_size]

        offspring: list[Expression] = []
        # Elites carried over to next population directly in standard selection
        if config.selection_method != "nsga2":
            next_population_elites = [candidate.tree for candidate in scored_parents_sorted[:config.elite_size]]
        else:
            next_population_elites = []

        while len(offspring) < config.population_size - len(next_population_elites):
            if config.selection_method == "nsga2":
                parent_a = _nsga2_tournament_select(parent_metrics, rng, config.tournament_size)
            else:
                parent_a = _tournament_select(parent_pool, rng, config.tournament_size)

            if rng.random() < config.crossover_rate:
                if config.selection_method == "nsga2":
                    parent_b = _nsga2_tournament_select(parent_metrics, rng, config.tournament_size)
                else:
                    parent_b = _tournament_select(parent_pool, rng, config.tournament_size)
                child = crossover_trees(parent_a.tree, parent_b.tree, rng, config.max_depth)
            else:
                child = parent_a.tree

            if rng.random() < config.mutation_rate:
                child = mutate_tree(child, rng, config.variables, config.max_depth)

            offspring.append(child)

        # 2. Main generation loop (generations 1 to G)
        for generation in range(1, config.generations + 1):
            G = config.generations
            progress = generation / G if G > 0 else 1.0
            if progress < 0.3:
                current_lambda = 0.0
            elif progress < 0.8:
                r = (progress - 0.3) / (0.8 - 0.3)
                current_lambda = 1.0 + r * (50.0 - 1.0)
            else:
                current_lambda = 10000.0

            # Re-evaluate parent fitness to keep penalties synchronized with current_lambda
            scored_parents = [
                dataclasses.replace(
                    c,
                    fitness=(c.rmse + c.stability_penalty + current_lambda * c.dim_error + config.complexity_lambda * get_node_count(c.tree))
                    if math.isfinite(c.rmse) and math.isfinite(c.stability_penalty)
                    else math.inf
                )
                for c in scored_parents
            ]

            if use_numpy_backend:
                assert inputs_np is not None and targets_np is not None
                scored_offspring = [score_tree_numpy(tree, inputs_np, targets_np, strategy, var_dims=var_dims, dim_penalty_lambda=current_lambda) for tree in offspring]
            else:
                scored_offspring = [score_tree(tree, dataset, strategy, var_dims=var_dims, dim_penalty_lambda=current_lambda) for tree in offspring]

            if config.complexity_lambda > 0.0:
                scored_offspring = [
                    dataclasses.replace(c, fitness=c.fitness + config.complexity_lambda * get_node_count(c.tree))
                    if math.isfinite(c.fitness) else c
                    for c in scored_offspring
                ]

            # Survivor selection
            if config.selection_method == "nsga2":
                # Combine parents and offspring
                combined_pool = scored_parents + scored_offspring
                # Select top N survivors
                scored_parents = nsga2_select(combined_pool, config.population_size)
            else:
                # Elites from scored_parents carried forward, rest are filled by offspring
                scored_elites = scored_parents_sorted[:config.elite_size]
                scored_parents = scored_elites + scored_offspring[:config.population_size - config.elite_size]

            scored_parents_sorted = sorted(scored_parents, key=_score_sort_key)
            generation_best = scored_parents_sorted[0]
            if _score_sort_key(generation_best) < _score_sort_key(best_candidate):
                best_candidate = generation_best

            # Periodic constant polishing for top candidates
            if config.periodic_polish_interval > 0 and generation % config.periodic_polish_interval == 0 and generation < config.generations:
                # Polish top 5% of the population
                polish_count = max(1, int(len(scored_parents) * 0.05))
                for idx in range(polish_count):
                    candidate_to_polish = scored_parents_sorted[idx]
                    polished = polish_candidate(
                        candidate_to_polish,
                        dataset,
                        strategy,
                        maxiter=15,  # quick polish during search
                        method="L-BFGS-B",
                    )
                    parent_idx = scored_parents.index(candidate_to_polish)
                    scored_parents[parent_idx] = polished

                # Re-sort and update best candidate
                scored_parents_sorted = sorted(scored_parents, key=_score_sort_key)
                generation_best = scored_parents_sorted[0]
                if _score_sort_key(generation_best) < _score_sort_key(best_candidate):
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

            # Form next parent pool
            if config.selection_method == "nsga2":
                parent_metrics = assign_nsga2_metrics(scored_parents)
            else:
                pool_size = max(config.elite_size + 1, config.population_size // 2)
                parent_pool = scored_parents_sorted[:pool_size]
                next_population_elites = [candidate.tree for candidate in scored_parents_sorted[:config.elite_size]]

            offspring = []
            while len(offspring) < config.population_size - len(next_population_elites):
                if config.selection_method == "nsga2":
                    parent_a = _nsga2_tournament_select(parent_metrics, rng, config.tournament_size)
                else:
                    parent_a = _tournament_select(parent_pool, rng, config.tournament_size)

                if rng.random() < config.crossover_rate:
                    if config.selection_method == "nsga2":
                        parent_b = _nsga2_tournament_select(parent_metrics, rng, config.tournament_size)
                    else:
                        parent_b = _tournament_select(parent_pool, rng, config.tournament_size)
                    child = crossover_trees(parent_a.tree, parent_b.tree, rng, config.max_depth)
                else:
                    child = parent_a.tree

                if rng.random() < config.mutation_rate:
                    child = mutate_tree(child, rng, config.variables, config.max_depth)

                offspring.append(child)

    assert best_candidate is not None
    return SearchResult(
        best_candidate=best_candidate,
        history=tuple(history),
        generations_completed=config.generations,
    )


def _random_terminal(rng: random.Random, variables: Sequence[str]) -> Expression:
    p = rng.random()
    if variables and p < 0.40:
        return VariableLeaf(rng.choice(variables))
    elif p < 0.70:
        return ConstantOne()
    else:
        return ConstantLeaf(rng.uniform(-1.0, 1.0))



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
        if math.isfinite(prediction) and math.isfinite(target) and abs(prediction) < 1e50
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
    p = rng.random()
    if variables and p < 0.70:
        return VariableLeaf(rng.choice(variables))
    elif p < 0.85:
        return ConstantOne()
    else:
        return ConstantLeaf(rng.uniform(-1.0, 1.0))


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


def get_node_count(tree: Expression) -> int:
    """Recursively count the number of nodes in the EML tree."""
    if isinstance(tree, EMLNode):
        return 1 + get_node_count(tree.left) + get_node_count(tree.right)
    return 1


def compute_pareto_fronts(population: list[CandidateScore]) -> list[list[int]]:
    """Compute the Pareto fronts of a population using non-dominated sorting.

    Objectives to minimize: (fitness, node_count).
    Returns a list of lists of indices into the population representing each front.
    """
    n = len(population)
    objs = []
    for c in population:
        fit_val = c.fitness if math.isfinite(c.fitness) else 1e100
        nc = get_node_count(c.tree)
        objs.append((fit_val, nc))

    dominates = [[] for _ in range(n)]
    dominated_by_count = [0] * n
    fronts = [[]]

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            obj_i = objs[i]
            obj_j = objs[j]
            if (obj_i[0] <= obj_j[0] and obj_i[1] <= obj_j[1]) and (
                obj_i[0] < obj_j[0] or obj_i[1] < obj_j[1]
            ):
                dominates[i].append(j)
            elif (obj_j[0] <= obj_i[0] and obj_j[1] <= obj_i[1]) and (
                obj_j[0] < obj_i[0] or obj_j[1] < obj_i[1]
            ):
                dominated_by_count[i] += 1

        if dominated_by_count[i] == 0:
            fronts[0].append(i)

    i = 0
    while len(fronts[i]) > 0:
        next_front = []
        for p in fronts[i]:
            for q in dominates[p]:
                dominated_by_count[q] -= 1
                if dominated_by_count[q] == 0:
                    next_front.append(q)
        i += 1
        fronts.append(next_front)

    if not fronts[-1]:
        fronts.pop()

    return fronts


def compute_crowding_distances(population: list[CandidateScore], front_indices: list[int]) -> dict[int, float]:
    """Compute crowding distances for individuals in a single front."""
    distances = {idx: 0.0 for idx in front_indices}
    if len(front_indices) <= 2:
        for idx in front_indices:
            distances[idx] = math.inf
        return distances

    fit_vals = []
    nc_vals = []
    for idx in front_indices:
        c = population[idx]
        fit_vals.append((idx, c.fitness if math.isfinite(c.fitness) else 1e100))
        nc_vals.append((idx, get_node_count(c.tree)))

    # Objective 1: Fitness
    fit_vals.sort(key=lambda x: x[1])
    min_fit, max_fit = fit_vals[0][1], fit_vals[-1][1]
    distances[fit_vals[0][0]] = math.inf
    distances[fit_vals[-1][0]] = math.inf
    fit_range = max_fit - min_fit
    if fit_range > 0:
        for i in range(1, len(fit_vals) - 1):
            idx = fit_vals[i][0]
            distances[idx] += (fit_vals[i+1][1] - fit_vals[i-1][1]) / fit_range

    # Objective 2: Node Count
    nc_vals.sort(key=lambda x: x[1])
    min_nc, max_nc = nc_vals[0][1], nc_vals[-1][1]
    distances[nc_vals[0][0]] = math.inf
    distances[nc_vals[-1][0]] = math.inf
    nc_range = max_nc - min_nc
    if nc_range > 0:
        for i in range(1, len(nc_vals) - 1):
            idx = nc_vals[i][0]
            distances[idx] += (nc_vals[i+1][1] - nc_vals[i-1][1]) / nc_range

    return distances


def assign_nsga2_metrics(population: list[CandidateScore]) -> list[tuple[CandidateScore, int, float]]:
    """Compute Pareto rank and crowding distance for each individual in the population."""
    fronts = compute_pareto_fronts(population)
    metrics = [None] * len(population)

    for rank, front in enumerate(fronts):
        distances = compute_crowding_distances(population, front)
        for idx in front:
            metrics[idx] = (population[idx], rank, distances[idx])

    return metrics


def nsga2_select(population: list[CandidateScore], count: int) -> list[CandidateScore]:
    """Select 'count' individuals from the population using NSGA-II selection."""
    fronts = compute_pareto_fronts(population)
    selected_indices = []

    for front in fronts:
        if len(selected_indices) + len(front) <= count:
            selected_indices.extend(front)
        else:
            distances = compute_crowding_distances(population, front)
            sorted_front = sorted(front, key=lambda idx: distances[idx], reverse=True)
            slots_needed = count - len(selected_indices)
            selected_indices.extend(sorted_front[:slots_needed])
            break

    return [population[idx] for idx in selected_indices]


def _nsga2_tournament_select(
    pool_metrics: Sequence[tuple[CandidateScore, int, float]],
    rng: random.Random,
    tournament_size: int,
) -> CandidateScore:
    sampled = rng.sample(list(pool_metrics), k=min(tournament_size, len(pool_metrics)))
    best = min(sampled, key=lambda x: (x[1], -x[2]))
    return best[0]


__all__ = [
    "AffineTransform",
    "CandidateScore",
    "GenerationSummary",
    "SearchConfig",
    "SearchDataset",
    "SearchResult",
    "build_cosine_macro",
    "build_division_macro",
    "build_macro_seed_library",
    "build_offset_macro",
    "build_product_macro",
    "build_sine_macro",
    "collect_constants",
    "crear_macro_coseno",
    "crear_macro_division",
    "crear_macro_offset",
    "crear_macro_producto",
    "crear_macro_seno",
    "crossover_trees",
    "generate_random_tree",
    "get_node_count",
    "initialize_population",
    "mutate_tree",
    "replace_constants",
    "run_search",
    "score_tree",
    "score_tree_numpy",
]
