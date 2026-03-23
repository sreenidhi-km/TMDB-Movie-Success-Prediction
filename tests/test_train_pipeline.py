"""Tests for end-to-end training pipeline orchestration."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from tmdb_success.train_pipeline import main


def test_train_pipeline_generates_expected_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    raw_movies_df: pd.DataFrame,
) -> None:
    """It should run main pipeline and write core artifact files."""
    dataset_path = tmp_path / "movies.csv"
    artifact_dir = tmp_path / "artifacts"
    raw_movies_df.to_csv(dataset_path, index=False)

    monkeypatch.setenv("TMDB_DATASET_PATH", str(dataset_path))
    monkeypatch.setenv("ARTIFACT_DIR", str(artifact_dir))
    monkeypatch.setenv("TRAIN_SAMPLE_SIZE", "180")

    main()

    expected = {
        "best_model.joblib",
        "metadata.json",
        "model_metrics.csv",
        "supervised_metrics.csv",
        "clustering_metrics.csv",
        "cluster_profiles.csv",
        "feature_importance.csv",
        "eda_overview.txt",
    }
    produced = {path.name for path in artifact_dir.iterdir()}
    assert expected.issubset(produced)
