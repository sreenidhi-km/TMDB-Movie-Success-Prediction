"""Train full TMDB pipeline and persist artifacts for Streamlit."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pandas as pd

from tmdb_success.artifacts import save_bundle
from tmdb_success.clustering import run_clustering_analysis
from tmdb_success.config import (
    get_artifact_dir,
    get_dataset_path,
    get_train_sample_size,
)
from tmdb_success.data import load_dataset, sample_for_training
from tmdb_success.eda import build_eda_summary
from tmdb_success.explainability import compute_feature_importance
from tmdb_success.modeling import (
    build_temporal_labeled_frames,
    get_model_baseline,
    train_supervised_models,
)


def main() -> None:
    """Execute end-to-end training, evaluation and artifact persistence."""
    dataset_path = get_dataset_path()
    artifact_dir = get_artifact_dir()
    sample_size = get_train_sample_size()

    raw_df = load_dataset(dataset_path)
    sampled_raw_df = sample_for_training(
        raw_df, sample_size=sample_size, random_state=42
    )
    prepared_df, train_df, test_df, threshold = build_temporal_labeled_frames(
        sampled_raw_df,
        holdout_year=2025,
        quantile=0.7,
    )

    baseline_metrics = get_model_baseline(train_df=train_df, test_df=test_df)
    result = train_supervised_models(
        train_df=train_df,
        test_df=test_df,
        random_state=42,
        n_iter=4,
        cv=3,
    )
    combined_metrics = pd.concat([baseline_metrics, result.metrics], ignore_index=True)

    clustering_df = sample_for_training(
        prepared_df, sample_size=min(sample_size, 20000), random_state=42
    )
    clustering = run_clustering_analysis(clustering_df)
    explain_features = cast(pd.DataFrame, test_df.loc[:, result.feature_columns])
    feature_importance = compute_feature_importance(
        estimator=result.best_estimator,
        features=explain_features,
        max_samples=800,
    )
    eda_summary = build_eda_summary(prepared_df)

    save_bundle(
        artifact_dir=artifact_dir,
        estimator=result.best_estimator,
        feature_columns=result.feature_columns,
        metrics=combined_metrics,
        best_model_name=result.best_model_name,
    )

    artifact_dir.mkdir(parents=True, exist_ok=True)
    combined_metrics.to_csv(artifact_dir / "supervised_metrics.csv", index=False)
    clustering.metrics.to_csv(artifact_dir / "clustering_metrics.csv", index=False)
    clustering.cluster_profiles.to_csv(
        artifact_dir / "cluster_profiles.csv", index=False
    )
    feature_importance.to_csv(artifact_dir / "feature_importance.csv", index=False)

    overview = eda_summary["dataset_overview"]
    overview["training_sample_size"] = int(len(prepared_df))
    overview["target_threshold"] = float(threshold)
    overview["source_dataset_path"] = str(dataset_path)
    Path(artifact_dir / "eda_overview.txt").write_text(
        "\n".join([f"{key}: {value}" for key, value in overview.items()]),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
