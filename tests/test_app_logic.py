"""Tests for Streamlit-facing app logic helpers."""

from __future__ import annotations

import pandas as pd

from tmdb_success.app_logic import build_single_prediction_frame


def test_build_single_prediction_frame_has_model_feature_columns() -> None:
    """It should transform user inputs into one-row model dataframe."""
    frame = build_single_prediction_frame(
        release_year=2025,
        release_month=3,
        release_day=11,
        primary_genre="Drama",
        genre_count=2,
        overview_word_count=35,
        title_word_count=3,
        has_poster=1,
        original_language="en",
    )

    assert isinstance(frame, pd.DataFrame)
    assert frame.shape[0] == 1
    assert "primary_genre" in frame.columns
    assert "genre_count" in frame.columns
