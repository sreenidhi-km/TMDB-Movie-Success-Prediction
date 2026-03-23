"""Supervised modeling pipeline for TMDB success prediction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from tmdb_success.preprocessing import clean_movies_dataframe, create_success_target

MODEL_NAMES = [
    "logistic_regression",
    "random_forest",
    "extra_trees",
    "hist_gradient_boosting",
]


@dataclass(slots=True)
class ModelTrainingResult:
    """Trained model artifacts and evaluation outputs."""

    metrics: pd.DataFrame
    best_model_name: str
    best_estimator: Pipeline
    feature_columns: list[str]
    threshold: float


FEATURE_COLUMNS = [
    "release_year",
    "release_month",
    "release_day",
    "primary_genre",
    "genre_count",
    "overview_word_count",
    "title_word_count",
    "has_poster",
    "original_language",
]


def temporal_train_test_split(
    prepared_df: pd.DataFrame, holdout_year: int = 2025
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split data using temporal holdout to prevent leakage."""
    train_df = cast(
        pd.DataFrame, prepared_df.loc[prepared_df["release_year"] < holdout_year].copy()
    )
    test_df = cast(
        pd.DataFrame,
        prepared_df.loc[prepared_df["release_year"] == holdout_year].copy(),
    )
    if train_df.empty or test_df.empty:
        raise ValueError("Temporal split failed: train/test cannot be empty")
    return train_df, test_df


def _build_preprocessor() -> ColumnTransformer:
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

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )


def _candidate_model_spaces(
    random_state: int,
) -> dict[str, tuple[object, dict[str, list[object]]]]:
    return {
        "logistic_regression": (
            LogisticRegression(max_iter=2000, random_state=random_state),
            {
                "model__C": [0.1, 0.5, 1.0, 2.0],
                "model__class_weight": [None, "balanced"],
            },
        ),
        "random_forest": (
            RandomForestClassifier(random_state=random_state),
            {
                "model__n_estimators": [120, 180],
                "model__max_depth": [None, 8, 12],
                "model__min_samples_split": [2, 5],
            },
        ),
        "extra_trees": (
            ExtraTreesClassifier(random_state=random_state),
            {
                "model__n_estimators": [120, 180],
                "model__max_depth": [None, 8, 12],
                "model__min_samples_split": [2, 5],
            },
        ),
        "hist_gradient_boosting": (
            HistGradientBoostingClassifier(random_state=random_state),
            {
                "model__max_depth": [None, 4, 8],
                "model__learning_rate": [0.03, 0.05, 0.1],
                "model__max_iter": [120, 200],
            },
        ),
    }


def build_temporal_labeled_frames(
    raw_df: pd.DataFrame,
    holdout_year: int = 2025,
    quantile: float = 0.7,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, float]:
    """Create train/test labels without fitting target logic on holdout year."""
    cleaned = clean_movies_dataframe(raw_df)
    train_clean = cast(
        pd.DataFrame, cleaned.loc[cleaned["release_year"] < holdout_year].copy()
    )
    test_clean = cast(
        pd.DataFrame, cleaned.loc[cleaned["release_year"] == holdout_year].copy()
    )
    if train_clean.empty or test_clean.empty:
        raise ValueError("Temporal split failed: train/test cannot be empty")

    train_labeled, threshold = create_success_target(train_clean, quantile=quantile)
    test_scored, _ = create_success_target(test_clean, quantile=quantile)
    test_labeled = test_scored.copy()
    test_labeled["is_success"] = (test_labeled["success_score"] >= threshold).astype(
        int
    )

    prepared = cast(
        pd.DataFrame, pd.concat([train_labeled, test_labeled], ignore_index=True)
    )
    return prepared, train_labeled, test_labeled, float(threshold)


def _compute_binary_metrics(
    y_true: pd.Series, preds: np.ndarray, probs: np.ndarray
) -> dict[str, float]:
    """Compute stable binary metrics without undefined metric warnings."""
    has_pred_pos = bool(np.any(preds == 1))
    has_true_pos = bool(np.any(y_true.to_numpy() == 1))

    f1 = float(f1_score(y_true, preds)) if has_pred_pos and has_true_pos else 0.0
    precision = float(precision_score(y_true, preds)) if has_pred_pos else 0.0
    recall = float(recall_score(y_true, preds)) if has_true_pos else 0.0
    accuracy = float(accuracy_score(y_true, preds))
    roc_auc = _safe_roc_auc(y_true, probs)

    return {
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "accuracy": accuracy,
        "roc_auc": roc_auc,
    }


def get_model_baseline(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute baseline classifier metrics for comparison table."""
    x_train = cast(pd.DataFrame, train_df.loc[:, FEATURE_COLUMNS])
    y_train = cast(pd.Series, train_df.loc[:, "is_success"])
    x_test = cast(pd.DataFrame, test_df.loc[:, FEATURE_COLUMNS])
    y_test = cast(pd.Series, test_df.loc[:, "is_success"])

    from sklearn.dummy import DummyClassifier

    baseline_pipeline = Pipeline(
        steps=[
            ("preprocessor", _build_preprocessor()),
            (
                "model",
                DummyClassifier(strategy="most_frequent", random_state=random_state),
            ),
        ]
    )
    baseline_pipeline.fit(x_train, y_train)
    preds = baseline_pipeline.predict(x_test)
    probs = baseline_pipeline.predict_proba(x_test)[:, 1]
    metrics = _compute_binary_metrics(y_true=y_test, preds=preds, probs=probs)

    row = {
        "model": "dummy_baseline",
        **metrics,
    }
    return pd.DataFrame([row])


def _safe_roc_auc(y_true: pd.Series, y_prob: np.ndarray) -> float:
    unique = y_true.nunique()
    if unique < 2:
        return 0.5
    return float(roc_auc_score(y_true, y_prob))


def train_supervised_models(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    random_state: int = 42,
    n_iter: int = 8,
    cv: int = 3,
) -> ModelTrainingResult:
    """Train and tune at least four supervised models, then evaluate on holdout."""
    x_train = cast(pd.DataFrame, train_df.loc[:, FEATURE_COLUMNS])
    y_train = cast(pd.Series, train_df.loc[:, "is_success"])
    x_test = cast(pd.DataFrame, test_df.loc[:, FEATURE_COLUMNS])
    y_test = cast(pd.Series, test_df.loc[:, "is_success"])

    spaces = _candidate_model_spaces(random_state=random_state)
    rows: list[dict[str, float | str]] = []
    best_f1 = -1.0
    best_name = ""
    best_estimator: Pipeline | None = None

    for model_name in MODEL_NAMES:
        estimator, search_space = spaces[model_name]
        pipeline = Pipeline(
            steps=[
                ("preprocessor", _build_preprocessor()),
                ("model", estimator),
            ]
        )

        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=search_space,
            n_iter=min(n_iter, len(next(iter(search_space.values()))) * 2),
            scoring="f1",
            cv=cv,
            random_state=random_state,
            n_jobs=1,
            refit=True,
        )
        search.fit(x_train, y_train)

        tuned = search.best_estimator_
        preds = tuned.predict(x_test)
        probs = tuned.predict_proba(x_test)[:, 1]
        metrics = _compute_binary_metrics(y_true=y_test, preds=preds, probs=probs)

        f1 = metrics["f1"]
        row: dict[str, float | str] = {
            "model": model_name,
            **metrics,
        }
        rows.append(row)

        if f1 > best_f1:
            best_f1 = f1
            best_name = model_name
            best_estimator = tuned

    if best_estimator is None:
        raise RuntimeError("No model trained successfully")

    metrics = (
        pd.DataFrame(rows).sort_values("f1", ascending=False).reset_index(drop=True)
    )
    threshold = float(train_df["success_score"].quantile(0.7))
    return ModelTrainingResult(
        metrics=metrics,
        best_model_name=best_name,
        best_estimator=best_estimator,
        feature_columns=FEATURE_COLUMNS,
        threshold=threshold,
    )
