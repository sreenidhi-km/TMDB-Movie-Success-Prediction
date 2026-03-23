"""Smoke tests for Streamlit module loading and helper execution."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from tmdb_success.train_pipeline import main


def test_streamlit_helpers_work_with_generated_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    raw_movies_df: pd.DataFrame,
) -> None:
    """It should load streamlit module and execute cached loaders."""
    dataset_path = tmp_path / "movies.csv"
    artifact_dir = tmp_path / "artifacts"
    raw_movies_df.to_csv(dataset_path, index=False)

    monkeypatch.setenv("TMDB_DATASET_PATH", str(dataset_path))
    monkeypatch.setenv("ARTIFACT_DIR", str(artifact_dir))
    monkeypatch.setenv("TRAIN_SAMPLE_SIZE", "180")

    main()

    streamlit_path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    spec = importlib.util.spec_from_file_location("streamlit_app", streamlit_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    prepared = module._load_prepared_data()  # noqa: SLF001
    bundle = module._load_model_bundle()  # noqa: SLF001

    assert not prepared.empty
    assert hasattr(bundle, "estimator")
