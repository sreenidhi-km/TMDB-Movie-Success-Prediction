"""Tests for data loading and preprocessing."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from tmdb_success.data import REQUIRED_COLUMNS, load_dataset
from tmdb_success.preprocessing import clean_movies_dataframe, create_success_target


def test_load_dataset_validates_required_columns(tmp_path: Path) -> None:
    """It should fail when required columns are missing."""
    bad_df = pd.DataFrame({"tmdb_id": [1], "title": ["A"]})
    csv_path = tmp_path / "bad.csv"
    bad_df.to_csv(csv_path, index=False)

    with pytest.raises(ValueError):
        load_dataset(csv_path)


def test_load_dataset_reads_full_schema(tmp_path: Path) -> None:
    """It should read csv data and keep expected schema."""
    df = pd.DataFrame(
        {
            "tmdb_id": [1, 2],
            "title": ["A", "B"],
            "original_title": ["A0", "B0"],
            "release_date": ["2021-01-01", "2022-01-01"],
            "genres": ["Drama", "Comedy"],
            "vote_average": [6.1, 7.2],
            "vote_count": [100, 200],
            "popularity": [1.1, 2.2],
            "original_language": ["en", "fr"],
            "overview": ["text1", "text2"],
            "poster_url": ["https://a", "https://b"],
        }
    )
    csv_path = tmp_path / "good.csv"
    df.to_csv(csv_path, index=False)

    loaded = load_dataset(csv_path)
    assert set(REQUIRED_COLUMNS).issubset(set(loaded.columns))
    assert len(loaded) == len(df)


def test_clean_movies_dataframe_engineers_expected_features(
    raw_movies_df: pd.DataFrame,
) -> None:
    """It should create clean feature columns used by models."""
    cleaned = clean_movies_dataframe(raw_movies_df)

    expected_columns = {
        "release_year",
        "release_month",
        "primary_genre",
        "genre_count",
        "overview_word_count",
        "title_word_count",
        "has_poster",
    }
    assert expected_columns.issubset(set(cleaned.columns))
    assert cleaned["title"].isna().sum() == 0
    assert cleaned["overview"].isna().sum() == 0
    assert cleaned["primary_genre"].isna().sum() == 0
    assert cleaned["release_year"].between(2021, 2025).all()


def test_create_success_target_returns_binary_target(
    raw_movies_df: pd.DataFrame,
) -> None:
    """It should create deterministic binary labels and score column."""
    cleaned = clean_movies_dataframe(raw_movies_df)
    labeled, threshold = create_success_target(cleaned, quantile=0.75)

    assert "success_score" in labeled.columns
    assert "is_success" in labeled.columns
    assert labeled["is_success"].isin([0, 1]).all()
    assert 0.0 <= threshold <= 1.0


def test_create_success_target_rejects_invalid_quantile(
    raw_movies_df: pd.DataFrame,
) -> None:
    """It should reject quantiles outside (0, 1)."""
    cleaned = clean_movies_dataframe(raw_movies_df)
    with pytest.raises(ValueError):
        create_success_target(cleaned, quantile=1.0)
