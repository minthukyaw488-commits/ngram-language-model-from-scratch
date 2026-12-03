"""Paths shared by the application and experiment commands."""

from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
REPLAY_RESULTS = PROJECT_DIR / ".repro" / "results"
