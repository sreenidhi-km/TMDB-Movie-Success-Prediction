"""Model explainability helpers (SHAP-first with deterministic fallback)."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline


def _extract_shap_array(shap_values: Any) -> np.ndarray:
    """Normalize SHAP values output to a 2D ndarray."""
    values = np.asarray(shap_values.values)
    if values.ndim == 3:
        return values[:, :, -1]
    return values


def compute_feature_importance(
    estimator: Pipeline,
    features: pd.DataFrame,
    max_samples: int = 800,
) -> pd.DataFrame:
    """Compute feature importance using SHAP, with safe fallback if SHAP fails."""
    preprocessor = estimator.named_steps["preprocessor"]
    model = estimator.named_steps["model"]

    sampled = features.head(max_samples).copy()
    transformed = preprocessor.transform(sampled)
    transformed_arr = (
        transformed if isinstance(transformed, np.ndarray) else transformed.toarray()
    )

    feature_names = preprocessor.get_feature_names_out().tolist()

    try:
        explainer = shap.Explainer(model, transformed_arr)
        shap_values = explainer(transformed_arr)
        shap_arr = _extract_shap_array(shap_values)
        importance = np.mean(np.abs(shap_arr), axis=0)
        output = pd.DataFrame(
            {
                "feature": feature_names,
                "importance": importance,
                "method": "shap",
            }
        )
    except (ValueError, RuntimeError, TypeError, AttributeError) as exc:
        warnings.warn(
            f"SHAP explainability failed; using fallback importance. Reason: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        if hasattr(model, "feature_importances_"):
            importance = np.asarray(model.feature_importances_)
        elif hasattr(model, "coef_"):
            coef = np.asarray(model.coef_)
            importance = np.abs(coef).ravel()
        else:
            variances = np.var(transformed_arr, axis=0)
            importance = np.asarray(variances, dtype=float)

        if np.allclose(importance.sum(), 0.0):
            variances = np.var(transformed_arr, axis=0)
            importance = np.asarray(variances, dtype=float)

        output = pd.DataFrame(
            {
                "feature": feature_names,
                "importance": importance,
                "method": "fallback",
            }
        )

    return output.sort_values("importance", ascending=False).reset_index(drop=True)
