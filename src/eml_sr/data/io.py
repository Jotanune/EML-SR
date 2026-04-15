"""Dataset loading and deterministic splitting utilities."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import pandas as pd


@dataclass(frozen=True, slots=True)
class TabularDataset:
    """Simple in-memory tabular dataset for regression experiments."""

    features: tuple[str, ...]
    samples: tuple[dict[str, float], ...]
    targets: tuple[float, ...]

    def __post_init__(self) -> None:
        normalized_features = tuple(feature.strip() for feature in self.features if feature.strip())
        normalized_samples = tuple({key: float(value) for key, value in sample.items()} for sample in self.samples)
        normalized_targets = tuple(float(target) for target in self.targets)
        if not normalized_features:
            raise ValueError("TabularDataset requires at least one feature.")
        if len(normalized_samples) != len(normalized_targets):
            raise ValueError("TabularDataset samples and targets must have the same length.")

        object.__setattr__(self, "features", normalized_features)
        object.__setattr__(self, "samples", normalized_samples)
        object.__setattr__(self, "targets", normalized_targets)


def load_csv_dataset(
    path: str | Path,
    target_column: str,
    feature_columns: Sequence[str] | None = None,
) -> TabularDataset:
    """Load a CSV regression dataset into a stable in-memory structure."""

    dataframe = pd.read_csv(path)
    if target_column not in dataframe.columns:
        raise ValueError(f"Target column '{target_column}' is not present in the CSV.")

    features = tuple(feature_columns) if feature_columns is not None else tuple(
        column for column in dataframe.columns if column != target_column
    )
    if not features:
        raise ValueError("At least one feature column is required.")

    missing_columns = [column for column in features if column not in dataframe.columns]
    if missing_columns:
        raise ValueError(f"Missing feature columns: {', '.join(missing_columns)}")

    samples = tuple(
        {feature: float(row[feature]) for feature in features}
        for _, row in dataframe.iterrows()
    )
    targets = tuple(float(value) for value in dataframe[target_column].tolist())
    return TabularDataset(features=features, samples=samples, targets=targets)


def split_dataset(
    dataset: TabularDataset,
    train_fraction: float = 0.8,
    seed: int = 0,
) -> tuple[TabularDataset, TabularDataset]:
    """Split a dataset deterministically into train and test subsets."""

    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be between 0 and 1.")

    indices = list(range(len(dataset.samples)))
    rng = random.Random(seed)
    rng.shuffle(indices)

    train_size = max(1, min(len(indices) - 1, int(round(len(indices) * train_fraction))))
    train_indices = sorted(indices[:train_size])
    test_indices = sorted(indices[train_size:])

    return _subset_dataset(dataset, train_indices), _subset_dataset(dataset, test_indices)


def _subset_dataset(dataset: TabularDataset, indices: Sequence[int]) -> TabularDataset:
    return TabularDataset(
        features=dataset.features,
        samples=tuple(dataset.samples[index] for index in indices),
        targets=tuple(dataset.targets[index] for index in indices),
    )


__all__ = ["TabularDataset", "load_csv_dataset", "split_dataset"]
