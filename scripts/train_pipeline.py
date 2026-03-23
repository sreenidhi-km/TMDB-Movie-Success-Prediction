"""Compatibility wrapper to run training pipeline from scripts/."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"


def main() -> None:
    """Insert src into path and run package training pipeline."""
    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))

    from tmdb_success.train_pipeline import main as package_main

    package_main()


if __name__ == "__main__":
    main()
