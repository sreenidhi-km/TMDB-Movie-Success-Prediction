"""Tests for supervised modeling pipeline."""

from __future__ import annotations

import pandas as pd

from tmdb_success.modeling import (
    MODEL_NAMES,
    build_temporal_labeled_frames,
    temporal_train_test_split,
    train_supervised_models,
)
from tmdb_success.preprocessing import clean_movies_dataframe, create_success_target


def test_temporal_train_test_split_uses_2025_as_holdout(
    raw_movies_df: pd.DataFrame,
) -> None:
    """It should split train/test by release year with 2025 held out."""
    cleaned = clean_movies_dataframe(raw_movies_df)
    labeled, _ = create_success_target(cleaned)

    train_df, test_df = temporal_train_test_split(labeled, holdout_year=2025)

    assert not train_df.empty
    assert not test_df.empty
    assert (train_df["release_year"] < 2025).all()
    assert (test_df["release_year"] == 2025).all()


def test_train_supervised_models_returns_ranked_metrics(
    raw_movies_df: pd.DataFrame,
) -> None:
    """It should train 4+ models and return model ranking with metrics."""
    _, train_df, test_df, _ = build_temporal_labeled_frames(raw_movies_df)

    result = train_supervised_models(
        train_df=train_df,
        test_df=test_df,
        random_state=42,
        n_iter=2,
        cv=2,
    )

    metrics = result.metrics
    assert len(metrics) == len(MODEL_NAMES)
    assert {"model", "f1", "precision", "recall", "accuracy", "roc_auc"}.issubset(
        set(metrics.columns)
    )
    assert metrics["f1"].between(0, 1).all()
    assert result.best_model_name in MODEL_NAMES


def test_best_model_predicts_binary_output(raw_movies_df: pd.DataFrame) -> None:
    """It should produce binary predictions and probabilities."""
    _, train_df, test_df, _ = build_temporal_labeled_frames(raw_movies_df)

    result = train_supervised_models(
        train_df=train_df,
        test_df=test_df,
        random_state=42,
        n_iter=2,
        cv=2,
    )

    feature_columns = result.feature_columns
    sample = test_df[feature_columns].head(4)
    preds = result.best_estimator.predict(sample)
    probs = result.best_estimator.predict_proba(sample)[:, 1]

    assert len(preds) == len(sample)
    assert set(preds).issubset({0, 1})
    assert len(probs) == len(sample)
    assert ((probs >= 0.0) & (probs <= 1.0)).all()


def test_build_temporal_labeled_frames_avoids_holdout_leakage(
    raw_movies_df: pd.DataFrame,
) -> None:
    """It should create labels from train stats and then apply threshold to holdout."""
    prepared, train_df, test_df, threshold = build_temporal_labeled_frames(
        raw_movies_df,
        holdout_year=2025,
        quantile=0.7,
    )

    assert not prepared.empty
    assert not train_df.empty
    assert not test_df.empty
    assert (train_df["release_year"] < 2025).all()
    assert (test_df["release_year"] == 2025).all()
    assert 0.0 <= threshold <= 1.0
