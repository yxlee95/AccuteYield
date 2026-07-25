"""Exploratory Data Analysis (EDA) for EPL match data.

Entry point script that executes comprehensive EDA:
1. Loads raw match data
2. Analyzes raw data for missing values, outliers, distributions
3. Builds pre-match engineered features
4. Analyzes engineered feature distributions, correlations, collinearity
5. Generates density plots, boxplots, histograms for all numeric features
6. Generates scatter plots against target variables (TotalGoals, Result)
7. Runs hypothesis tests and correlation analysis
8. Outputs CSV summaries, correlation matrices, and 450+ diagnostic plots

Usage:
    python scripts/run_eda.py

Outputs:
    - outputs/eda/eda_report.md: summary report with findings
    - outputs/eda/*.csv: missing/outlier/correlation/hypothesis test summaries
    - outputs/eda/figures/*: density, boxplot, histogram, scatter, correlation plots
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from accuteyield.data import load_matches
from accuteyield.eda import run_eda


def main() -> None:
    """Execute full EDA pipeline and print summary to stdout."""
    matches = load_matches()
    summary = run_eda(matches)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()