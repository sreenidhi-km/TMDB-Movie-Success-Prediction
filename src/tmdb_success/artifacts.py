"""Artifact persistence utilities for trained models and reports."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline


@dataclass(slots=True)
class ModelBundle:
    """Loaded model bundle used by the Streamlit frontend."""

    estimator: Pipeline
    feature_columns: list[str]
    metrics: pd.DataFrame
    best_model_name: str


def save_bundle(
    artifact_dir: Path,
    estimator: Pipeline,
    feature_columns: list[str],
    metrics: pd.DataFrame,
    best_model_name: str,
) -> None:
    """Persist model estimator, metadata, and evaluation metrics."""
    artifact_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(estimator, artifact_dir / "best_model.joblib")
    metrics.to_csv(artifact_dir / "model_metrics.csv", index=False)

    metadata: dict[str, Any] = {
        "feature_columns": feature_columns,
        "best_model_name": best_model_name,
    }
    (artifact_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


def load_bundle(artifact_dir: Path) -> ModelBundle:
    """Load persisted model bundle for inference and reporting."""
    metadata_path = artifact_dir / "metadata.json"
    model_path = artifact_dir / "best_model.joblib"
    metrics_path = artifact_dir / "model_metrics.csv"

    if (
        not metadata_path.exists()
        or not model_path.exists()
        or not metrics_path.exists()
    ):
        raise FileNotFoundError(
            "Model artifacts are missing. Run training pipeline first to generate artifacts."
        )

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    estimator = joblib.load(model_path)
    metrics = pd.read_csv(metrics_path)

    return ModelBundle(
        estimator=estimator,
        feature_columns=list(metadata["feature_columns"]),
        metrics=metrics,
        best_model_name=str(metadata["best_model_name"]),
    )
