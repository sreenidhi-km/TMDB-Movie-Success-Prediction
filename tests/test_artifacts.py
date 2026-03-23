"""Tests for artifact persistence and loading."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from tmdb_success.artifacts import load_bundle, save_bundle
from tmdb_success.modeling import (
    build_temporal_labeled_frames,
    train_supervised_models,
)


def test_save_and_load_model_bundle(
    tmp_path: Path, raw_movies_df: pd.DataFrame
) -> None:
    """It should persist and reload trained model bundle."""
    _, train_df, test_df, _ = build_temporal_labeled_frames(raw_movies_df)
    result = train_supervised_models(train_df, test_df, n_iter=2, cv=2)

    bundle_dir = tmp_path / "bundle"
    save_bundle(
        artifact_dir=bundle_dir,
        estimator=result.best_estimator,
        feature_columns=result.feature_columns,
        metrics=result.metrics,
        best_model_name=result.best_model_name,
    )

    loaded = load_bundle(bundle_dir)
    assert loaded.best_model_name == result.best_model_name
    assert loaded.feature_columns == result.feature_columns
    assert not loaded.metrics.empty
