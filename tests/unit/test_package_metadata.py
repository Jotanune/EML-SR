"""Package metadata smoke tests."""

from __future__ import annotations

import importlib


def test_package_exposes_version_and_default_backend() -> None:
    package = importlib.import_module("eml_sr")

    assert package.__version__ == "0.1.0"
    assert package.DEFAULT_BACKEND == "jax"
