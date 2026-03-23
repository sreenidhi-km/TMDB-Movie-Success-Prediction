"""Tests for explainability helpers."""

from __future__ import annotations

import pandas as pd

from tmdb_success.explainability import compute_feature_importance
from tmdb_success.modeling import (
    build_temporal_labeled_frames,
    train_supervised_models,
)


def test_compute_feature_importance_returns_ranked_table(
    raw_movies_df: pd.DataFrame,
) -> None:
    """It should return non-empty feature importances sorted descending."""
    _, train_df, test_df, _ = build_temporal_labeled_frames(raw_movies_df)
    result = train_supervised_models(train_df, test_df, n_iter=2, cv=2)

    importance = compute_feature_importance(
        result.best_estimator, test_df[result.feature_columns]
    )

    assert not importance.empty
    assert {"feature", "importance", "method"}.issubset(set(importance.columns))
    assert importance["importance"].iloc[0] >= importance["importance"].iloc[-1]
