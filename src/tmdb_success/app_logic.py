"""Pure app helper logic shared by Streamlit pages and tests."""

from __future__ import annotations

import pandas as pd

from tmdb_success.modeling import FEATURE_COLUMNS


def build_single_prediction_frame(
    release_year: int,
    release_month: int,
    release_day: int,
    primary_genre: str,
    genre_count: int,
    overview_word_count: int,
    title_word_count: int,
    has_poster: int,
    original_language: str,
) -> pd.DataFrame:
    """Build one-row inference dataframe with exactly model feature columns."""
    data = {
        "release_year": [release_year],
        "release_month": [release_month],
        "release_day": [release_day],
        "primary_genre": [primary_genre],
        "genre_count": [genre_count],
        "overview_word_count": [overview_word_count],
        "title_word_count": [title_word_count],
        "has_poster": [has_poster],
        "original_language": [original_language],
    }
    frame = pd.DataFrame(data)
    return frame[FEATURE_COLUMNS]
