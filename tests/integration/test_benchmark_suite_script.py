"""Integration tests for the benchmark suite CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def test_run_benchmark_suite_script_outputs_json(tmp_path: Path) -> None:
    dataset_root = tmp_path / "datasets"
    dataset_root.mkdir()
    (dataset_root / "constant.csv").write_text("x,target\n0,1\n1,1\n2,1\n3,1\n", encoding="utf-8")
    manifest_path = tmp_path / "manifest.csv"
    manifest_path.write_text(
        "name,dataset,target_column,feature_columns,expected_formula,train_fraction,split_seed,success_rmse,min_valid_ratio\n"
        "constant-one,constant.csv,target,x,1,0.5,3,1e-9,1.0\n",
        encoding="utf-8",
    )

    completed = subprocess.run(
        [
            sys.executable,
            "scripts\\run_benchmark_suite.py",
            str(manifest_path),
            "--dataset-root",
            str(dataset_root),
            "--strategy",
            "soft_clipping",
            "--variables",
            "x",
            "--population-size",
            "12",
            "--generations",
            "3",
            "--max-depth",
            "2",
            "--random-seed",
            "5",
            "--required-successes",
            "1",
        ],
        check=True,
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parents[2],
    )

    payload = json.loads(completed.stdout)
    assert payload["total_cases"] == 1
    assert payload["successful_cases"] == 1
    assert payload["meets_rediscovery_target"] is True
    assert payload["case_results"][0]["case_name"] == "constant-one"
