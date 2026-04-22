#!/usr/bin/env python3
"""
Purpose: Generate a benchmark manifest from a directory of CSV datasets.
Input: A directory containing CSV benchmark files.
Output: JSON summary to stdout and a CSV manifest file on disk.
Usage: python scripts/generate_feynman_manifest.py <dataset_root> --output <manifest_path>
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

from eml_sr.data import generate_feynman_manifest


def main(args: argparse.Namespace) -> dict[str, object]:
    """Generate the manifest and return a structured summary."""

    written_cases = generate_feynman_manifest(
        dataset_root=args.dataset_root,
        manifest_path=args.output,
        train_fraction=args.train_fraction,
        split_seed=args.split_seed,
        success_rmse=args.success_rmse,
        min_valid_ratio=args.min_valid_ratio,
    )
    return {
        "dataset_root": str(Path(args.dataset_root).resolve()),
        "manifest_path": str(Path(args.output).resolve()),
        "written_cases": written_cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a Feynman-style benchmark manifest from CSV files.")
    parser.add_argument("dataset_root", help="Directory containing CSV benchmark datasets.")
    parser.add_argument("--output", "-o", required=True, help="Output CSV manifest path.")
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
