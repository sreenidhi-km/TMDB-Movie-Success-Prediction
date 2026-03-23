"""FastAPI backend serving ML model predictions and dataset analytics.

Run:
    PYTHONPATH=src uvicorn backend:app --reload --port 8000
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from tmdb_success.artifacts import load_bundle
from tmdb_success.clustering import run_clustering_analysis
from tmdb_success.config import get_artifact_dir, get_dataset_path
from tmdb_success.data import load_dataset
from tmdb_success.eda import build_eda_summary
from tmdb_success.modeling import FEATURE_COLUMNS, build_temporal_labeled_frames

app = FastAPI(title="TMDB Movie Success API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------
@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": "1.0.0"}


# ---------------------------------------------------------------------------
# Lazy loaders
# ---------------------------------------------------------------------------
_DATAFRAME: pd.DataFrame | None = None
_PREPARED: pd.DataFrame | None = None
_BUNDLE: Any = None
_ARTIFACT_DIR: Path | None = None


def _get_raw_df() -> pd.DataFrame:
    global _DATAFRAME
    if _DATAFRAME is None:
        _DATAFRAME = load_dataset(get_dataset_path())
    return _DATAFRAME


def _get_prepared_df() -> pd.DataFrame:
    global _PREPARED
    if _PREPARED is None:
        raw = _get_raw_df()
        _PREPARED, _, _, _ = build_temporal_labeled_frames(
            raw, holdout_year=2025, quantile=0.7
        )
    return _PREPARED


def _get_bundle() -> Any:
    global _BUNDLE
    if _BUNDLE is None:
        _BUNDLE = load_bundle(get_artifact_dir())
    return _BUNDLE


def _get_artifact_dir() -> Path:
    global _ARTIFACT_DIR
    if _ARTIFACT_DIR is None:
        _ARTIFACT_DIR = get_artifact_dir()
    return _ARTIFACT_DIR


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
class PredictionInput(BaseModel):
    release_year: int = 2025
    release_month: int = 6
    release_day: int = 15
    primary_genre: str = "Drama"
    genre_count: int = 2
    overview_word_count: int = 50
    title_word_count: int = 3
    has_poster: int = 1
    original_language: str = "en"


class PredictionOutput(BaseModel):
    probability: float
    prediction: int
    label: str


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/overview")
def get_overview() -> dict[str, Any]:
    df = _get_prepared_df()
    summary = build_eda_summary(df)
    return {
        "overview": summary["dataset_overview"],
        "missing": summary["missing_report"]
        .sort_values("missing_count", ascending=False)
        .head(15)
        .to_dict(orient="records"),
    }


@app.get("/api/eda")
def get_eda() -> dict[str, Any]:
    df = _get_prepared_df()
    year_counts = df["release_year"].value_counts().sort_index()
    vote_avg = df["vote_average"].dropna().tolist()
    sample = df.sample(min(5000, len(df)), random_state=42)
    scatter_success = sample[sample["is_success"] == 1][["vote_count", "popularity"]].to_dict(orient="records")
    scatter_fail = sample[sample["is_success"] == 0][["vote_count", "popularity"]].to_dict(orient="records")
    return {
        "year_counts": {
            "labels": year_counts.index.astype(str).tolist(),
            "values": year_counts.values.tolist(),
        },
        "vote_average": vote_avg[:5000],
        "scatter": {"success": scatter_success, "fail": scatter_fail},
    }


@app.get("/api/models")
def get_models() -> dict[str, Any]:
    artifact_dir = _get_artifact_dir()
    metrics_path = artifact_dir / "supervised_metrics.csv"
    if not metrics_path.exists():
        return {"error": "No metrics found. Run training pipeline."}
    metrics = pd.read_csv(metrics_path)
    best_idx = metrics["f1"].idxmax()
    return {
        "models": metrics.to_dict(orient="records"),
        "best_model": metrics.loc[best_idx, "model"],
        "best_f1": float(metrics.loc[best_idx, "f1"]),
    }


@app.get("/api/importance")
def get_feature_importance() -> dict[str, Any]:
    artifact_dir = _get_artifact_dir()
    path = artifact_dir / "feature_importance.csv"
    if not path.exists():
        return {"features": []}
    df = pd.read_csv(path)
    # Return top 20 only
    top = df.head(20)
    return {
        "features": top.to_dict(orient="records"),
        "method": str(df["method"].iloc[0]) if "method" in df.columns else "unknown",
    }


@app.get("/api/clustering")
def get_clustering() -> dict[str, Any]:
    artifact_dir = _get_artifact_dir()
    metrics_path = artifact_dir / "clustering_metrics.csv"
    profiles_path = artifact_dir / "cluster_profiles.csv"

    metrics = []
    profiles = []
    if metrics_path.exists():
        metrics = pd.read_csv(metrics_path).to_dict(orient="records")
    if profiles_path.exists():
        profiles = pd.read_csv(profiles_path).to_dict(orient="records")

    # Also get scatter data from KMeans
    df = _get_prepared_df()
    clustering = run_clustering_analysis(df)
    kmeans = clustering.kmeans_labeled
    sample = kmeans.sample(min(3000, len(kmeans)), random_state=42)
    scatter_data = []
    for cid in sorted(sample["cluster_kmeans"].unique()):
        mask = sample["cluster_kmeans"] == cid
        scatter_data.append(
            {
                "cluster": int(cid),
                "points": sample.loc[mask, ["vote_count", "popularity"]].to_dict(
                    orient="records"
                ),
            }
        )

    return {
        "metrics": metrics,
        "profiles": profiles,
        "scatter": scatter_data,
    }


@app.get("/api/insights")
def get_insights() -> dict[str, Any]:
    artifact_dir = _get_artifact_dir()
    result: dict[str, Any] = {}

    model_path = artifact_dir / "supervised_metrics.csv"
    if model_path.exists():
        m = pd.read_csv(model_path)
        best_idx = m["f1"].idxmax()
        result["best_model"] = m.loc[best_idx, "model"]
        result["best_f1"] = float(m.loc[best_idx, "f1"])
        result["num_models"] = len(m)

    cluster_path = artifact_dir / "clustering_metrics.csv"
    if cluster_path.exists():
        result["clustering"] = pd.read_csv(cluster_path).to_dict(orient="records")

    profile_path = artifact_dir / "cluster_profiles.csv"
    if profile_path.exists():
        result["profiles"] = pd.read_csv(profile_path).to_dict(orient="records")

    importance_path = artifact_dir / "feature_importance.csv"
    if importance_path.exists():
        df = pd.read_csv(importance_path)
        result["top_features"] = df.head(10).to_dict(orient="records")

    return result


@app.get("/api/options")
def get_options() -> dict[str, Any]:
    df = _get_prepared_df()
    return {
        "genres": sorted(df["primary_genre"].dropna().unique().tolist()),
        "languages": sorted(df["original_language"].dropna().unique().tolist()),
    }


@app.post("/api/predict", response_model=PredictionOutput)
def predict(inp: PredictionInput) -> PredictionOutput:
    data = {col: [getattr(inp, col)] for col in FEATURE_COLUMNS}
    frame = pd.DataFrame(data)
    bundle = _get_bundle()
    prob = float(bundle.estimator.predict_proba(frame)[0][1])
    pred = int(bundle.estimator.predict(frame)[0])
    return PredictionOutput(
        probability=prob,
        prediction=pred,
        label="SUCCESS" if pred == 1 else "NOT SUCCESS",
    )
