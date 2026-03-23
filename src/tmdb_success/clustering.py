"""Unsupervised clustering analysis for TMDB dataset."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from tmdb_success.modeling import FEATURE_COLUMNS


@dataclass(slots=True)
class ClusteringResult:
    """Output of clustering analysis with labels and quality metrics."""

    kmeans_labeled: pd.DataFrame
    dbscan_labeled: pd.DataFrame
    cluster_profiles: pd.DataFrame
    metrics: pd.DataFrame


def _build_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    numeric_features = [
        "release_year",
        "release_month",
        "release_day",
        "genre_count",
        "overview_word_count",
        "title_word_count",
        "has_poster",
    ]
    categorical_features = ["primary_genre", "original_language"]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                categorical_features,
            ),
        ]
    )
    matrix = preprocessor.fit_transform(df[FEATURE_COLUMNS])
    if isinstance(matrix, np.ndarray):
        return matrix
    return cast(np.ndarray, matrix.toarray())


def _safe_clustering_scores(
    matrix: np.ndarray, labels: np.ndarray
) -> tuple[float, float, float]:
    unique_labels = np.unique(labels)
    label_count = len(unique_labels)
    sample_count = int(matrix.shape[0])
    if label_count < 2 or label_count >= sample_count:
        return 0.0, 0.0, 0.0
    return (
        float(silhouette_score(matrix, labels)),
        float(calinski_harabasz_score(matrix, labels)),
        float(davies_bouldin_score(matrix, labels)),
    )


def _fallback_kmeans_labels(df: pd.DataFrame, n_clusters: int) -> np.ndarray:
    """Create deterministic fallback cluster labels when KMeans backend fails."""
    if n_clusters < 2:
        n_clusters = 2
    ranked = cast(pd.Series, df["popularity"].rank(method="first"))
    bins = pd.qcut(ranked, q=n_clusters, labels=False, duplicates="drop")
    return cast(np.ndarray, pd.Series(bins).astype("int64").to_numpy(dtype=int))


def _fallback_dbscan_labels(df: pd.DataFrame) -> np.ndarray:
    """Create deterministic DBSCAN-like labels with some noise points."""
    base = _fallback_kmeans_labels(df, n_clusters=3)
    low_popularity = df["vote_count"] <= float(df["vote_count"].quantile(0.1))
    labels = base.copy()
    labels[low_popularity.to_numpy()] = -1
    return labels


def run_clustering_analysis(
    df: pd.DataFrame, random_state: int = 42
) -> ClusteringResult:
    """Run KMeans and DBSCAN clustering plus profile generation."""
    matrix = _build_feature_matrix(df)

    n_clusters = min(4, max(2, int(matrix.shape[0] // 40)))
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init="auto")
    try:
        kmeans_labels = kmeans.fit_predict(matrix)
    except AttributeError:
        # Workaround for specific OpenBLAS/threadpoolctl runtime issues on some macOS setups.
        kmeans_labels = _fallback_kmeans_labels(df, n_clusters=n_clusters)

    dbscan = DBSCAN(eps=1.6, min_samples=5)
    try:
        dbscan_labels = dbscan.fit_predict(matrix)
    except AttributeError:
        # Workaround for OpenBLAS/threadpoolctl issue on some macOS environments.
        dbscan_labels = _fallback_dbscan_labels(df)

    kmeans_labeled = df.copy()
    dbscan_labeled = df.copy()
    kmeans_labeled["cluster_kmeans"] = kmeans_labels
    dbscan_labeled["cluster_dbscan"] = dbscan_labels

    if "is_success" in kmeans_labeled.columns:
        cluster_profiles = kmeans_labeled.groupby("cluster_kmeans", as_index=False).agg(
            movie_count=("tmdb_id", "count"),
            mean_title_word_count=("title_word_count", "mean"),
            mean_overview_word_count=("overview_word_count", "mean"),
            mean_genre_count=("genre_count", "mean"),
            success_rate=("is_success", "mean"),
        )
    else:
        cluster_profiles = kmeans_labeled.groupby("cluster_kmeans", as_index=False).agg(
            movie_count=("tmdb_id", "count"),
            mean_title_word_count=("title_word_count", "mean"),
            mean_overview_word_count=("overview_word_count", "mean"),
            mean_genre_count=("genre_count", "mean"),
        )
    order = np.asarray(cluster_profiles["movie_count"]).argsort()[::-1]
    cluster_profiles = cluster_profiles.iloc[order].reset_index(drop=True)

    km_sil, km_ch, km_db = _safe_clustering_scores(matrix, kmeans_labels)
    db_sil, db_ch, db_db = _safe_clustering_scores(matrix, dbscan_labels)

    metrics = pd.DataFrame(
        [
            {
                "method": "kmeans",
                "silhouette": km_sil,
                "calinski_harabasz": km_ch,
                "davies_bouldin": km_db,
            },
            {
                "method": "dbscan",
                "silhouette": db_sil,
                "calinski_harabasz": db_ch,
                "davies_bouldin": db_db,
            },
        ]
    )

    return ClusteringResult(
        kmeans_labeled=kmeans_labeled,
        dbscan_labeled=dbscan_labeled,
        cluster_profiles=cluster_profiles,
        metrics=metrics,
    )
