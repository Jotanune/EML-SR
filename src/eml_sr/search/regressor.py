"""scikit-learn compatible EMLRegressor wrapper for Symbolic Regression."""

from __future__ import annotations

import math
import random
from typing import Dict, List, Sequence, Union

import numpy as np

try:
    from sklearn.base import BaseEstimator, RegressorMixin
except ImportError:
    class BaseEstimator:
        pass
    class RegressorMixin:
        pass

from eml_sr.ast import Expression
from eml_sr.search import (
    CandidateScore,
    SearchConfig,
    SearchDataset,
    polish_tree_jax,
    polish_tree_numpy,
    run_search,
)
from eml_sr.stabilization import ComplexDomainStrategy, SoftClippingStrategy, StabilizationStrategy
from eml_sr.compiler import compile_tree, CompiledExpression


class EMLRegressor(BaseEstimator, RegressorMixin):
    """EMLRegressor is a stable Symbolic Regression estimator following scikit-learn standard.

    It searches for exact/approximate symbolic formulas using a Memetic Algorithm pipeline
    and JAX-based constant polishing under the ComplexDomainStrategy.
    """

    def __init__(
        self,
        population: int = 200,
        generations: int = 100,
        max_depth: int = 3,
        elite_size: int = 2,
        mutation_rate: float = 0.35,
        crossover_rate: float = 0.65,
        tournament_size: int = 3,
        random_seed: int = 0,
        macro_seed_ratio: float = 0.2,
        selection_method: str = "nsga2",
        complexity_lambda: float = 0.0,
        periodic_polish_interval: int = 15,
        dimensional_shield: str | None = "annealing",
        jax_polish: bool = True,
        max_polish_iter: int = 150,
    ):
        self.population = population
        self.generations = generations
        self.max_depth = max_depth
        self.elite_size = elite_size
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.tournament_size = tournament_size
        self.random_seed = random_seed
        self.macro_seed_ratio = macro_seed_ratio
        self.selection_method = selection_method
        self.complexity_lambda = complexity_lambda
        self.periodic_polish_interval = periodic_polish_interval
        self.dimensional_shield = dimensional_shield
        self.jax_polish = jax_polish
        self.max_polish_iter = max_polish_iter

    def fit(
        self,
        X: np.ndarray | Sequence[Sequence[float]],
        y: np.ndarray | Sequence[float],
        units: Union[Sequence[Sequence[float]], Dict[str, Sequence[float]], None] = None,
    ) -> EMLRegressor:
        """Fit the symbolic regression model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training vector, where n_samples is the number of samples and
            n_features is the number of features.
        y : array-like of shape (n_samples,)
            Target vector relative to X.
        units : list of physical dimensions, dict, or None, default=None
            Physical dimensions for each feature in X. Represented as SI unit vectors.
            If length is less than 5, it will be padded with zeros on the right.
            Example: [[1, 0, 0], [0, 1, -2]] for Mass, Length, Time, etc.
            Or a dict: {"x0": [1, 0, 0], "x1": [0, 1, -2]}

        Returns
        -------
        self : EMLRegressor
            Fitted estimator.
        """
        # Determine feature names and shape
        # Check if X has columns attribute (e.g. Pandas DataFrame)
        if hasattr(X, "columns"):
            self.feature_names_in_ = list(X.columns)
            X_np = np.asarray(X, dtype=float)
        else:
            X_np = np.asarray(X, dtype=float)
            self.feature_names_in_ = [f"x{i}" for i in range(X_np.shape[1])]

        self.n_features_in_ = X_np.shape[1]
        y_np = np.asarray(y, dtype=float)

        if X_np.shape[0] != y_np.shape[0]:
            raise ValueError(f"Found input variables with inconsistent numbers of samples: {X_np.shape[0]} vs {y_np.shape[0]}")

        # Prepare SearchDataset
        samples = []
        for i in range(X_np.shape[0]):
            samples.append({feat: float(X_np[i, idx]) for idx, feat in enumerate(self.feature_names_in_)})
        dataset = SearchDataset(samples=tuple(samples), targets=tuple(y_np))

        # Handle units / dimensional shield mapping
        self.var_dims_ = None
        if units is not None:
            self.var_dims_ = {}
            if isinstance(units, dict):
                for var, u in units.items():
                    u_arr = np.asarray(u, dtype=float)
                    if len(u_arr) < 5:
                        u_arr = np.pad(u_arr, (0, 5 - len(u_arr)), "constant")
                    elif len(u_arr) > 5:
                        u_arr = u_arr[:5]
                    self.var_dims_[var] = u_arr
            else:
                for idx, feat in enumerate(self.feature_names_in_):
                    if idx < len(units):
                        u_arr = np.asarray(units[idx], dtype=float)
                        if len(u_arr) < 5:
                            u_arr = np.pad(u_arr, (0, 5 - len(u_arr)), "constant")
                        elif len(u_arr) > 5:
                            u_arr = u_arr[:5]
                        self.var_dims_[feat] = u_arr
                    else:
                        self.var_dims_[feat] = np.zeros(5, dtype=float)

        # Setup SearchConfig
        # Monkey patch maxiter=0 for the GA search (Nelder-Mead disabled in GA, run during final polish)
        import eml_sr.search.engine as eng
        from eml_sr.search.engine import (
            score_tree as orig_score_tree,
            score_tree_numpy as orig_score_tree_numpy,
            _score_tree_without_optimization,
            _score_tree_numpy_without_optimization,
        )
        from eml_sr.search.dimensions import get_dimensional_error

        def _patched_score_tree(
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

        def _patched_score_tree_np(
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

        # Apply patching
        eng.score_tree = _patched_score_tree
        eng.score_tree_numpy = _patched_score_tree_np

        try:
            # We subsample dataset for search to 100 points as done in feynman benchmark
            # to prevent extremely slow search
            if len(dataset.samples) > 100:
                rng_sub = random.Random(42)
                indices = rng_sub.sample(range(len(dataset.samples)), 100)
                search_dataset = SearchDataset(
                    samples=tuple(dataset.samples[i] for i in indices),
                    targets=tuple(dataset.targets[i] for i in indices),
                )
            else:
                search_dataset = dataset

            config = SearchConfig(
                variables=tuple(self.feature_names_in_),
                population_size=self.population,
                generations=self.generations,
                max_depth=self.max_depth,
                elite_size=self.elite_size,
                mutation_rate=self.mutation_rate,
                crossover_rate=self.crossover_rate,
                tournament_size=self.tournament_size,
                random_seed=self.random_seed,
                macro_seed_ratio=self.macro_seed_ratio,
                selection_method=self.selection_method,
                complexity_lambda=self.complexity_lambda,
                periodic_polish_interval=self.periodic_polish_interval,
            )

            # Strategy is ComplexDomainStrategy by default
            strategy = ComplexDomainStrategy()

            # If dimensional_shield is None, we ignore var_dims
            dims = self.var_dims_ if self.dimensional_shield is not None else None

            # Execute search
            search_result = run_search(search_dataset, config, strategy, var_dims=dims)
            best_candidate = search_result.best_candidate

        finally:
            # Restore original score functions
            eng.score_tree = orig_score_tree
            eng.score_tree_numpy = orig_score_tree_numpy

        # Perform final high-precision polish (JAX-based if specified, otherwise numpy-based)
        # We subsample up to 500 points for polishing
        if len(dataset.samples) > 500:
            rng_sub = random.Random(42)
            indices = rng_sub.sample(range(len(dataset.samples)), 500)
            polish_dataset = SearchDataset(
                samples=tuple(dataset.samples[i] for i in indices),
                targets=tuple(dataset.targets[i] for i in indices),
            )
        else:
            polish_dataset = dataset

        if self.jax_polish:
            try:
                polished_candidate = polish_tree_jax(
                    best_candidate.tree,
                    polish_dataset,
                    strategy,
                    best_candidate.affine_transform,
                    fit_affine=True,
                    maxiter=self.max_polish_iter,
                )
            except Exception:
                # Fallback to numpy polish if JAX fails
                polished_candidate = polish_tree_numpy(
                    best_candidate.tree,
                    polish_dataset,
                    strategy,
                    best_candidate.affine_transform,
                    fit_affine=True,
                    maxiter=self.max_polish_iter,
                )
        else:
            polished_candidate = polish_tree_numpy(
                best_candidate.tree,
                polish_dataset,
                strategy,
                best_candidate.affine_transform,
                fit_affine=True,
                maxiter=self.max_polish_iter,
            )

        # Store fitting results
        self.best_candidate_ = polished_candidate
        self.best_tree_ = polished_candidate.tree

        # Compile SymPy representation
        compiled = compile_tree(
            self.best_tree_,
            polished_candidate.affine_transform.scale,
            polished_candidate.affine_transform.bias,
            simplify=True,
        )
        self.best_equation_ = compiled.sympy_expression
        self.best_equation_str_ = compiled.human_readable
        self.history_ = search_result.history

        return self

    def predict(self, X: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
        """Predict regression target for X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input samples.

        Returns
        -------
        y : ndarray of shape (n_samples,)
            The predicted values.
        """
        if not hasattr(self, "best_tree_"):
            raise ValueError("This EMLRegressor instance is not fitted yet. Call 'fit' first.")

        if hasattr(X, "to_numpy"):
            X_np = np.asarray(X, dtype=float)
        else:
            X_np = np.asarray(X, dtype=float)

        if X_np.shape[1] != self.n_features_in_:
            raise ValueError(f"Number of features of the model must match the input. Model has {self.n_features_in_} features, input has {X_np.shape[1]}")

        strategy = ComplexDomainStrategy()
        affine = self.best_candidate_.affine_transform

        predictions = []
        for i in range(X_np.shape[0]):
            sample = {feat: float(X_np[i, idx]) for idx, feat in enumerate(self.feature_names_in_)}
            res = strategy.evaluate(self.best_tree_, sample)
            val = res.value.real if isinstance(res.value, complex) else res.value
            predictions.append(affine.scale * val + affine.bias)

        return np.array(predictions, dtype=float)

    def get_best_equation(self):
        """Get the best discovered equation as a SymPy expression."""
        if not hasattr(self, "best_equation_"):
            raise ValueError("This EMLRegressor instance is not fitted yet. Call 'fit' first.")
        return self.best_equation_
