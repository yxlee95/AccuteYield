"""Training pipeline orchestration.

Coordinates the full workflow:
1. Load raw match data
2. Engineer pre-match features (leakage-safe rolling lagged aggregates)
3. Fit and compare multiple models (result + goals targets)
4. Write outputs with fallback handling for locked files
5. Return metrics and predictions

Features safe-write helpers to handle file locks gracefully by writing
timestamped backups when default paths are locked.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from .config import OUTPUT_DIR
from .data import load_matches
from .features import build_prematch_features
from .modeling import fit_models


def _fallback_path(path: Path) -> Path:
    """Generate timestamped fallback filename when primary path is locked.
    
    Args:
        path: Original file path
        
    Returns:
        Path with timestamp inserted before extension (e.g., file_20260725_120000.csv)
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return path.with_name(f"{path.stem}_{timestamp}{path.suffix}")


def _safe_write_csv(df, path: Path) -> Path:
    """Write DataFrame to CSV with fallback on file lock.
    
    Args:
        df: DataFrame to write
        path: Target CSV path
        
    Returns:
        Actual path where file was written (primary or timestamped fallback)
    """
    try:
        df.to_csv(path, index=False)
        return path
    except PermissionError:
        fallback = _fallback_path(path)
        df.to_csv(fallback, index=False)
        return fallback


def _safe_write_json(payload: dict[str, object], path: Path) -> Path:
    """Write dict to JSON with fallback on file lock.
    
    Args:
        payload: Dict to serialize
        path: Target JSON path
        
    Returns:
        Actual path where file was written (primary or timestamped fallback)
    """
    try:
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path
    except PermissionError:
        fallback = _fallback_path(path)
        fallback.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return fallback


def run_training_pipeline() -> dict[str, object]:
    """Execute end-to-end training pipeline.
    
    Steps:
    1. Load raw match data
    2. Build pre-match engineered features with leakage safeguards
    3. Split into train (all seasons except latest) and test (latest season)
    4. Fit and compare result + goals models via time-series cross-validation
    5. Save trained model artifacts (pickle) and feature importance (CSV)
    6. Write predictions CSV and metrics JSON (with fallback on file locks)
    
    Returns:
        Dict with keys: holdout_season, train_matches, test_matches,
        result_model, result_model_comparison, goals_model, goals_model_comparison,
        home_goals_model, away_goals_model, model_artifacts, feature_importance_path,
        artifacts (file paths).
    """
    OUTPUT_DIR.mkdir(exist_ok=True)
    matches = load_matches()
    features = build_prematch_features(matches)
    metrics, predictions = fit_models(features, output_dir=OUTPUT_DIR)

    predictions_path = OUTPUT_DIR / "match_predictions_latest_season.csv"
    metrics_path = OUTPUT_DIR / "model_summary.json"
    written_predictions_path = _safe_write_csv(predictions, predictions_path)
    written_metrics_path = _safe_write_json(metrics, metrics_path)
    metrics["artifacts"] = {
        "predictions_path": str(written_predictions_path),
        "metrics_path": str(written_metrics_path),
    }
    _safe_write_json(metrics, written_metrics_path)
    return metrics