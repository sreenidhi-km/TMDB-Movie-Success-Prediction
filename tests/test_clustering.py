"""Tests for unsupervised clustering pipeline."""

from __future__ import annotations

import pandas as pd

from tmdb_success.clustering import run_clustering_analysis
from tmdb_success.modeling import build_temporal_labeled_frames


def test_run_clustering_analysis_returns_kmeans_and_dbscan(
    raw_movies_df: pd.DataFrame,
) -> None:
    """It should provide clustering outputs and evaluation tables."""
    prepared, _, _, _ = build_temporal_labeled_frames(raw_movies_df)
    result = run_clustering_analysis(prepared)

    assert not result.kmeans_labeled.empty
    assert "cluster_kmeans" in result.kmeans_labeled.columns
    assert "cluster_dbscan" in result.dbscan_labeled.columns
    assert not result.cluster_profiles.empty
    assert {"method", "silhouette", "calinski_harabasz", "davies_bouldin"}.issubset(
        result.metrics.columns
    )
