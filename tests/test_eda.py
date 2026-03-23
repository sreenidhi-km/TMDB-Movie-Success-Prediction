"""Tests for exploratory data analysis helpers."""

from __future__ import annotations

import pandas as pd

from tmdb_success.eda import build_eda_summary


def _sample_labeled_df() -> pd.DataFrame:
    """Create a tiny labeled frame for EDA tests."""
    return pd.DataFrame(
        {
            "tmdb_id": [1, 2, 3, 4],
            "primary_genre": ["Drama", "Comedy", "Drama", "Action"],
            "original_language": ["en", "en", "fr", "hi"],
            "release_year": [2021, 2021, 2022, 2022],
            "overview_word_count": [10, 20, 15, 4],
            "vote_average": [6.2, 7.1, 8.4, 5.2],
            "vote_count": [100, 150, 300, 20],
            "popularity": [1.2, 1.7, 2.9, 0.3],
            "is_success": [0, 1, 1, 0],
        }
    )


def test_build_eda_summary_contains_expected_sections() -> None:
    """It should produce all expected EDA summary blocks."""
    df = _sample_labeled_df()
    summary = build_eda_summary(df)

    expected_keys = {
        "dataset_overview",
        "missing_report",
        "top_genres",
        "top_languages",
        "yearly_movie_count",
        "yearly_success_rate",
    }
    assert expected_keys.issubset(set(summary.keys()))


def test_build_eda_summary_has_consistent_shapes() -> None:
    """It should return non-empty tabular outputs for charting."""
    df = _sample_labeled_df()
    summary = build_eda_summary(df)

    assert summary["dataset_overview"]["row_count"] == 4
    assert len(summary["top_genres"]) >= 1
    assert len(summary["top_languages"]) >= 1
    assert len(summary["yearly_movie_count"]) == 2
    assert len(summary["yearly_success_rate"]) == 2
