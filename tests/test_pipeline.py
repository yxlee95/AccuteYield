"""Unit tests for model training pipeline.

Validates core functionality:
- Feature engineering produces all required columns without data loss
- Training pipeline runs end-to-end and returns expected metric structure
- No breaking changes to the pipeline after code modifications

Run with: pytest tests/test_pipeline.py
"""
from __future__ import annotations

from accuteyield.data import load_matches
from accuteyield.features import build_prematch_features
from accuteyield.modeling import FEATURE_COLUMNS, fit_models


def test_feature_pipeline_has_no_missing_core_fields() -> None:
    """Verify feature engineering produces all 76 required columns.
    
    Steps:
    1. Load raw match data (first 50 matches)
    2. Build engineered features
    3. Validate all expected FEATURE_COLUMNS are present
    4. Validate target columns (Result, TotalGoals) exist
    
    This catches breaking changes to feature generation early.
    """
    matches = load_matches().head(50)
    features = build_prematch_features(matches)

    assert not features.empty
    assert set(FEATURE_COLUMNS).issubset(features.columns)
    assert "Result" in features.columns
    assert "TotalGoals" in features.columns


def test_training_pipeline_returns_expected_metric_keys() -> None:
    """Verify complete training pipeline runs and produces expected output structure.
    
    Steps:
    1. Load all raw match data
    2. Build engineered features for entire dataset
    3. Fit models (trains 7 models across result + 3 goals targets)
    4. Validate returned metrics dict contains all required keys
    5. Validate predictions DataFrame is non-empty
    
    This ensures the full end-to-end pipeline is functional and produces expected structure.
    Takes ~3-4 minutes to run on full dataset.
    """
    matches = load_matches()
    features = build_prematch_features(matches)
    metrics, predictions = fit_models(features)

    assert "result_model" in metrics
    assert "goals_model" in metrics
    assert metrics["test_matches"] > 0
    assert not predictions.empty