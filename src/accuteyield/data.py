"""Data loading utilities for EPL match dataset.

Handles loading and preprocessing the raw match CSV file, including:
- Parsing dates and times into datetime format
- Converting Round and Week to numeric types
- Extracting season start year from season string
- Sorting matches chronologically for time-series operations
"""
from __future__ import annotations

import pandas as pd

from .config import DATA_PATH


def load_matches() -> pd.DataFrame:
    """Load and preprocess EPL match data from CSV.
    
    Returns:
        DataFrame with columns including MatchID, Season, Date, Time, HomeTeam, AwayTeam,
        HomeScore, AwayScore, Result, and all match statistics (shots, possession, etc.),
        plus engineered datetime columns.
    """
    df = pd.read_csv(DATA_PATH)
    df["match_datetime"] = pd.to_datetime(
        df["Date"].astype(str) + " " + df["Time"].astype(str),
        dayfirst=True,
        errors="coerce",
    )
    df["Round"] = pd.to_numeric(df["Round"], errors="coerce")
    df["Week"] = pd.to_numeric(df["Week"], errors="coerce")
    df["season_start_year"] = df["Season"].str.split("-").str[0].astype(int)
    return df.sort_values(["match_datetime", "MatchID"]).reset_index(drop=True)