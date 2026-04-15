"""Tests for CSV ingestion and deterministic dataset splitting."""

from __future__ import annotations

from pathlib import Path

from eml_sr.data import TabularDataset, load_csv_dataset, split_dataset


def test_load_csv_dataset_reads_features_and_targets(tmp_path: Path) -> None:
    csv_path = tmp_path / "toy.csv"
    csv_path.write_text("x,y,target\n1,2,3\n4,5,9\n", encoding="utf-8")

    dataset = load_csv_dataset(csv_path, target_column="target")

    assert isinstance(dataset, TabularDataset)
    assert dataset.features == ("x", "y")
    assert dataset.targets == (3.0, 9.0)
    assert dataset.samples[0] == {"x": 1.0, "y": 2.0}


def test_split_dataset_is_reproducible_and_conservative(tmp_path: Path) -> None:
    csv_path = tmp_path / "toy.csv"
    csv_path.write_text("x,target\n0,0\n1,1\n2,2\n3,3\n4,4\n", encoding="utf-8")
    dataset = load_csv_dataset(csv_path, target_column="target")

    train_a, test_a = split_dataset(dataset, train_fraction=0.6, seed=7)
    train_b, test_b = split_dataset(dataset, train_fraction=0.6, seed=7)

    assert train_a.samples == train_b.samples
    assert test_a.samples == test_b.samples
    assert len(train_a.samples) == 3
    assert len(test_a.samples) == 2
    assert len(train_a.samples) + len(test_a.samples) == len(dataset.samples)
