"""Data loading utilities for TMDB dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = [
    "tmdb_id",
    "title",
    "original_title",
    "release_date",
    "genres",
    "vote_average",
    "vote_count",
    "popularity",
    "original_language",
    "overview",
    "poster_url",
]


def load_dataset(path: Path) -> pd.DataFrame:
    """Load TMDB dataset from CSV/Parquet and validate expected schema."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = (
        pd.read_parquet(path)
        if path.suffix.lower() == ".parquet"
        else pd.read_csv(path)
    )

    missing = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    return df


def sample_for_training(
    df: pd.DataFrame, sample_size: int, random_state: int = 42
) -> pd.DataFrame:
    """Subsample rows for resource-aware model training on low-memory devices."""
    if sample_size <= 0:
        raise ValueError("sample_size must be positive")
    if len(df) <= sample_size:
        return df.copy()
    return df.sample(n=sample_size, random_state=random_state).reset_index(drop=True)
