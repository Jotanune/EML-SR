"""Unit tests for EMLRegressor scikit-learn wrapper."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import sympy

from eml_sr import EMLRegressor


def test_regressor_basic_fit_predict():
    # Generate simple synthetic data: y = 2.5 * x0 + 1.2
    np.random.seed(42)
    X = np.random.uniform(1.0, 5.0, size=(20, 1))
    y = 2.5 * X[:, 0] + 1.2

    # Fit a fast regressor
    reg = EMLRegressor(
        population=10,
        generations=2,
        max_depth=3,
        random_seed=42,
        jax_polish=False,  # Use numpy polish to avoid JAX setup overhead in fast test
        max_polish_iter=10,
        dimensional_shield=None,
    )
    reg.fit(X, y)

    # Check properties
    assert hasattr(reg, "best_tree_")
    assert hasattr(reg, "best_equation_")
    assert hasattr(reg, "best_equation_str_")
    assert reg.n_features_in_ == 1
    assert reg.feature_names_in_ == ["x0"]

    # Predict
    preds = reg.predict(X)
    assert preds.shape == (20,)
    assert np.all(np.isfinite(preds))

    # Get best equation
    eq = reg.get_best_equation()
    assert isinstance(eq, sympy.Expr)


def test_regressor_pandas_dataframe():
    # DataFrame input
    np.random.seed(42)
    X_df = pd.DataFrame({
        "var_a": np.random.uniform(1.0, 5.0, size=(15,)),
        "var_b": np.random.uniform(1.0, 5.0, size=(15,)),
    })
    y = 1.5 * X_df["var_a"] - 2.0 * X_df["var_b"]

    reg = EMLRegressor(
        population=8,
        generations=2,
        max_depth=2,
        random_seed=12,
        jax_polish=False,
        max_polish_iter=5,
        dimensional_shield=None,
    )
    reg.fit(X_df, y)

    assert reg.n_features_in_ == 2
    assert reg.feature_names_in_ == ["var_a", "var_b"]

    preds = reg.predict(X_df)
    assert preds.shape == (15,)


def test_regressor_units_padding():
    X = np.random.uniform(1.0, 5.0, size=(10, 2))
    y = X[:, 0] * X[:, 1]

    # Test list units
    reg_list = EMLRegressor(
        population=5,
        generations=1,
        max_depth=2,
        jax_polish=False,
        max_polish_iter=1,
        dimensional_shield="annealing",
    )
    # Units for 2 variables, length 3 each (padded to 5)
    reg_list.fit(X, y, units=[[1, 0, 0], [0, 1, -2]])
    assert reg_list.var_dims_ is not None
    assert np.allclose(reg_list.var_dims_["x0"], [1.0, 0.0, 0.0, 0.0, 0.0])
    assert np.allclose(reg_list.var_dims_["x1"], [0.0, 1.0, -2.0, 0.0, 0.0])

    # Test dict units
    reg_dict = EMLRegressor(
        population=5,
        generations=1,
        max_depth=2,
        jax_polish=False,
        max_polish_iter=1,
        dimensional_shield="annealing",
    )
    reg_dict.fit(X, y, units={"x0": [0, 0, 1, 1], "x1": [1, 2, 3, 4, 5, 6]})
    assert reg_dict.var_dims_ is not None
    assert np.allclose(reg_dict.var_dims_["x0"], [0.0, 0.0, 1.0, 1.0, 0.0])  # padded
    assert np.allclose(reg_dict.var_dims_["x1"], [1.0, 2.0, 3.0, 4.0, 5.0])  # truncated


def test_regressor_not_fitted_error():
    reg = EMLRegressor()
    with pytest.raises(ValueError, match="not fitted yet"):
        reg.predict(np.array([[1.0]]))

    with pytest.raises(ValueError, match="not fitted yet"):
        reg.get_best_equation()


def test_regressor_feature_mismatch_error():
    X = np.random.uniform(1.0, 5.0, size=(10, 2))
    y = X[:, 0] + X[:, 1]

    reg = EMLRegressor(
        population=5,
        generations=1,
        max_depth=2,
        jax_polish=False,
        max_polish_iter=1,
        dimensional_shield=None,
    )
    reg.fit(X, y)

    # Calling predict with 1 feature instead of 2 should fail
    with pytest.raises(ValueError, match="Number of features"):
        reg.predict(np.array([[1.0]]))
