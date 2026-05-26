"""Top-level package for EML-SR."""

from __future__ import annotations

DEFAULT_BACKEND = "jax"
__version__ = "0.1.0"

from eml_sr.search import EMLRegressor

__all__ = ["DEFAULT_BACKEND", "__version__", "EMLRegressor"]
