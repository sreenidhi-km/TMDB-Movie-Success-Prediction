"""Preprocessing pipeline for TMDB movie records."""

from __future__ import annotations

from typing import Final

import pandas as pd

UNKNOWN_GENRE: Final[str] = "Unknown"


def _safe_text(value: object) -> str:
    """Convert nullable text-like value to safe string."""
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    return str(value)


def _extract_primary_genre(genres: str) -> str:
    """Extract first genre token from pipe-delimited genres."""
    stripped = genres.strip()
    if not stripped:
        return UNKNOWN_GENRE
    return stripped.split("|")[0].strip() or UNKNOWN_GENRE


def _count_genres(genres: str) -> int:
    """Count number of non-empty genres in pipe-delimited field."""
    stripped = genres.strip()
    if not stripped:
        return 0
    return len([token for token in stripped.split("|") if token.strip()])


def clean_movies_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw TMDB dataframe and generate model-friendly columns."""
    cleaned = df.copy()

    cleaned["title"] = cleaned["title"].fillna("Unknown Title")
    cleaned["overview"] = cleaned["overview"].fillna("")
    cleaned["genres"] = cleaned["genres"].fillna("")

    cleaned["release_date"] = pd.to_datetime(cleaned["release_date"], errors="coerce")
    cleaned = cleaned.dropna(subset=["release_date"]).reset_index(drop=True)

    cleaned["release_year"] = cleaned["release_date"].dt.year.astype(int)
    cleaned["release_month"] = cleaned["release_date"].dt.month.astype(int)
    cleaned["release_day"] = cleaned["release_date"].dt.day.astype(int)

    cleaned["title_word_count"] = cleaned["title"].apply(
        lambda v: len(_safe_text(v).split())
    )
    cleaned["overview_word_count"] = cleaned["overview"].apply(
        lambda v: len(_safe_text(v).split())
    )
    cleaned["primary_genre"] = cleaned["genres"].apply(_extract_primary_genre)
    cleaned["genre_count"] = cleaned["genres"].apply(_count_genres)
    cleaned["has_poster"] = cleaned["poster_url"].notna().astype(int)

    cleaned["original_language"] = cleaned["original_language"].fillna("unknown")

    numeric_columns = ["vote_average", "vote_count", "popularity"]
    for column in numeric_columns:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce").fillna(0.0)

    return cleaned


def create_success_target(
    df: pd.DataFrame, quantile: float = 0.75
) -> tuple[pd.DataFrame, float]:
    """Create success proxy score and binary target using quantile threshold."""
    if not 0 < quantile < 1:
        raise ValueError("quantile must be between 0 and 1")

    labeled = df.copy()

    score_components = pd.DataFrame(
        {
            "vote_avg_rank": labeled["vote_average"].rank(pct=True),
            "vote_count_rank": labeled["vote_count"].rank(pct=True),
            "popularity_rank": labeled["popularity"].rank(pct=True),
        }
    )

    labeled["success_score"] = (
        0.4 * score_components["vote_avg_rank"]
        + 0.3 * score_components["vote_count_rank"]
        + 0.3 * score_components["popularity_rank"]
    )

    threshold = float(labeled["success_score"].quantile(quantile))
    labeled["is_success"] = (labeled["success_score"] >= threshold).astype(int)
    return labeled, threshold
