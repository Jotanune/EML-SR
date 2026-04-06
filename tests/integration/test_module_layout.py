"""Integration tests for the initial runtime package surface."""

from __future__ import annotations

import importlib

import pytest


@pytest.mark.parametrize(
    "module_name",
    [
        "eml_sr.ast",
        "eml_sr.compiler",
        "eml_sr.data",
        "eml_sr.metrics",
        "eml_sr.search",
        "eml_sr.stabilization",
    ],
)
def test_runtime_modules_are_importable(module_name: str) -> None:
    module = importlib.import_module(module_name)

    assert module is not None
