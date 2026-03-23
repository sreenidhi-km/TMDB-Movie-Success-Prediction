"""Tests for environment-backed configuration helpers."""

from __future__ import annotations

import pytest

from tmdb_success.config import get_train_sample_size


def test_get_train_sample_size_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """It should parse TRAIN_SAMPLE_SIZE from environment."""
    monkeypatch.setenv("TRAIN_SAMPLE_SIZE", "1234")
    assert get_train_sample_size() == 1234


def test_get_train_sample_size_rejects_non_positive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It should reject non-positive sample size values."""
    monkeypatch.setenv("TRAIN_SAMPLE_SIZE", "0")

    with pytest.raises(ValueError):
        get_train_sample_size()
