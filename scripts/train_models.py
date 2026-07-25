"""Train EPL match prediction models with leakage-safe features.

Entry point script that executes the full training pipeline:
1. Loads match data from raw CSV
2. Builds pre-match engineered features (rolling lagged averages, Elo, form metrics)
3. Splits into train (all older seasons) and test (latest season holdout)
4. Trains and tunes Logistic Regression, XGBoost, and CatBoost classifiers for match result
5. Trains and tunes Poisson, XGBoost, and CatBoost regressors for goals (total/home/away)
6. Outputs metrics summary and match predictions to outputs/ folder

Usage:
    python scripts/train_models.py

Outputs:
    - outputs/model_summary.json: metric comparisons, selected model names, CV/holdout scores
    - outputs/match_predictions_latest_season_*.csv: predictions for latest season test set
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from accuteyield.pipeline import run_training_pipeline


def main() -> None:
    """Execute the full training pipeline and print metrics to stdout."""
    metrics = run_training_pipeline()
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()