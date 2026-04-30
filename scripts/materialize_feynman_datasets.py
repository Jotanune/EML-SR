#!/usr/bin/env python3
"""
Purpose: Generate benchmark CSV datasets from official Feynman equation catalog files.
Input: One or more catalog CSV paths from the official AI-Feynman database.
Output: JSON summary on stdout, generated dataset CSV files, and an optional manifest file.
Usage: python scripts/materialize_feynman_datasets.py FeynmanEquations.csv --output-dir datasets\\feynman --manifest datasets\\feynman\\manifest.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from eml_sr.data import (
    generate_feynman_catalog_manifest,
    load_feynman_equation_catalog,
    materialize_feynman_datasets,
)


def main(args: argparse.Namespace) -> dict[str, object]:
    """Materialize datasets from one or more Feynman equation catalogs."""

    specs = []
    for catalog_path in args.catalog_paths:
        specs.extend(load_feynman_equation_catalog(catalog_path))

    written = materialize_feynman_datasets(
        specs=tuple(specs),
        output_dir=args.output_dir,
        sample_count=args.sample_count,
        random_seed=args.random_seed,
    )
    manifest_path = None
    if args.manifest:
        generate_feynman_catalog_manifest(
            specs=tuple(specs),
            manifest_path=args.manifest,
            train_fraction=args.train_fraction,
            split_seed=args.split_seed,
            success_rmse=args.success_rmse,
            min_valid_ratio=args.min_valid_ratio,
        )
        manifest_path = str(Path(args.manifest).resolve())

    return {
        "catalog_count": len(args.catalog_paths),
        "spec_count": len(specs),
        "written_datasets": written,
        "output_dir": str(Path(args.output_dir).resolve()),
        "manifest_path": manifest_path,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Feynman benchmark CSV datasets from equation catalogs.")
    parser.add_argument("catalog_paths", nargs="+", help="One or more official Feynman equation catalog CSV paths.")
    parser.add_argument("--output-dir", required=True, help="Directory where the generated CSV datasets will be written.")
    parser.add_argument("--manifest", help="Optional manifest path to write alongside the generated datasets.")
    parser.add_argument("--sample-count", type=int, default=256, help="Number of sampled rows per equation.")
    parser.add_argument("--random-seed", type=int, default=0, help="Deterministic sampling seed.")
    parser.add_argument("--train-fraction", type=float, default=0.8, help="Train split fraction written into the manifest.")
    parser.add_argument("--split-seed", type=int, default=0, help="Deterministic split seed written into the manifest.")
    parser.add_argument("--success-rmse", type=float, default=1e-6, help="Success RMSE threshold written into the manifest.")
    parser.add_argument("--min-valid-ratio", type=float, default=1.0, help="Minimum valid ratio written into the manifest.")
    arguments = parser.parse_args()

    try:
        result = main(arguments)
        print(json.dumps(result, indent=2))
    except Exception as error:
        print(json.dumps({"error": str(error)}), file=sys.stderr)
        sys.exit(1)
