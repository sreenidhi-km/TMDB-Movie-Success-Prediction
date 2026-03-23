"""Configuration helpers for TMDB project."""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_DATASET_PATH = Path(
    "/Users/shivasaivemula/Downloads/TMDB Movies Dataset/tmdb_movies_2021_2025.csv"
)
DEFAULT_ARTIFACT_DIR = Path("artifacts")
DEFAULT_TRAIN_SAMPLE_SIZE = 50000


def get_dataset_path() -> Path:
    """Return dataset path from env or default constant."""
    value = os.getenv("TMDB_DATASET_PATH")
    if value:
        return Path(value)
    return DEFAULT_DATASET_PATH


def get_artifact_dir() -> Path:
    """Return artifact directory from env or default constant."""
    value = os.getenv("ARTIFACT_DIR")
    if value:
        return Path(value)
    return DEFAULT_ARTIFACT_DIR


def get_train_sample_size() -> int:
    """Return sample size used during training for resource constraints."""
    value = os.getenv("TRAIN_SAMPLE_SIZE")
    if value:
        parsed = int(value)
        if parsed <= 0:
            raise ValueError("TRAIN_SAMPLE_SIZE must be positive")
        return parsed
    return DEFAULT_TRAIN_SAMPLE_SIZE
