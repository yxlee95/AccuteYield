"""Project configuration and constants.

Defines:
- Paths to data and output directories
- Elo rating system parameters (home advantage, K-factor, regression)
- Feature engineering parameters (rolling window size)
"""
from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "AccuteYield_master_data.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

HOME_ADVANTAGE_ELO = 80.0
BASE_ELO = 1500.0
SEASON_ELO_REGRESSION = 0.75
ELO_K = 20.0
ROLLING_WINDOW = 5