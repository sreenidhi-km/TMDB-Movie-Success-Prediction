"""EDA helpers for TMDB movie success project."""

from __future__ import annotations

from typing import Any

import pandas as pd


def build_eda_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Build compact EDA summary tables used in notebooks and Streamlit."""
    missing_report = (
        df.isna()
        .sum()
        .rename("missing_count")
        .reset_index()
        .rename(columns={"index": "column"})
    )
    missing_report["missing_pct"] = (
        missing_report["missing_count"] / max(len(df), 1) * 100.0
    ).round(2)

    top_genres = (
        df["primary_genre"]
        .fillna("Unknown")
        .value_counts()
        .rename_axis("primary_genre")
        .reset_index(name="count")
        .head(12)
    )
    top_languages = (
        df["original_language"]
        .fillna("unknown")
        .value_counts()
        .rename_axis("original_language")
        .reset_index(name="count")
        .head(12)
    )
    yearly_movie_count = (
        df.groupby("release_year", as_index=False)
        .size()
        .rename(columns={"size": "movie_count"})
        .sort_values("release_year")
    )

    if "is_success" in df.columns:
        yearly_success_rate = (
            df.groupby("release_year", as_index=False)["is_success"]
            .mean()
            .rename(columns={"is_success": "success_rate"})
            .sort_values("release_year")
        )
    else:
        yearly_success_rate = pd.DataFrame(columns=["release_year", "success_rate"])

    dataset_overview = {
        "row_count": int(len(df)),
        "column_count": int(df.shape[1]),
        "year_min": int(df["release_year"].min())
        if "release_year" in df and not df.empty
        else None,
        "year_max": int(df["release_year"].max())
        if "release_year" in df and not df.empty
        else None,
        "success_rate": float(df["is_success"].mean())
        if "is_success" in df and not df.empty
        else None,
    }

    return {
        "dataset_overview": dataset_overview,
        "missing_report": missing_report,
        "top_genres": top_genres,
        "top_languages": top_languages,
        "yearly_movie_count": yearly_movie_count,
        "yearly_success_rate": yearly_success_rate,
    }
