"""Tests for baseline model scoring."""

from __future__ import annotations

import pandas as pd

from tmdb_success.modeling import (
    build_temporal_labeled_frames,
    get_model_baseline,
)


def test_get_model_baseline_returns_single_metric_row(
    raw_movies_df: pd.DataFrame,
) -> None:
    """It should produce one baseline metrics row with required columns."""
    _, train_df, test_df, _ = build_temporal_labeled_frames(raw_movies_df)

    baseline = get_model_baseline(train_df, test_df)

    assert baseline.shape[0] == 1
    assert baseline.iloc[0]["model"] == "dummy_baseline"
    assert {"f1", "precision", "recall", "accuracy", "roc_auc"}.issubset(
        set(baseline.columns)
    )
