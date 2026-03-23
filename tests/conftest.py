"""Shared pytest fixtures for TMDB project tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def raw_movies_df() -> pd.DataFrame:
    """Create a deterministic synthetic TMDB-like dataframe."""
    rng = np.random.default_rng(42)
    n_rows = 240

    years = rng.choice([2021, 2022, 2023, 2024, 2025], size=n_rows)
    months = rng.integers(1, 13, size=n_rows)
    days = rng.integers(1, 28, size=n_rows)
    genres = rng.choice(
        ["Drama|Action", "Comedy", "Thriller|Crime", "Romance", "Animation|Family"],
        size=n_rows,
    )
    languages = rng.choice(["en", "fr", "hi", "es"], size=n_rows)

    df = pd.DataFrame(
        {
            "tmdb_id": np.arange(1000, 1000 + n_rows),
            "title": [f"Movie {i}" for i in range(n_rows)],
            "original_title": [f"Original Movie {i}" for i in range(n_rows)],
            "release_date": [
                f"{year}-{int(month):02d}-{int(day):02d}"
                for year, month, day in zip(years, months, days, strict=True)
            ],
            "genres": genres,
            "vote_average": np.clip(
                rng.normal(loc=6.5, scale=1.2, size=n_rows), 1.0, 9.5
            ),
            "vote_count": rng.integers(10, 5000, size=n_rows),
            "popularity": np.clip(
                rng.lognormal(mean=1.0, sigma=0.8, size=n_rows), 0.01, 100.0
            ),
            "original_language": languages,
            "overview": [f"Overview text for movie {i}" for i in range(n_rows)],
            "poster_url": [f"https://image.tmdb.org/{i}.jpg" for i in range(n_rows)],
        }
    )
    return df
