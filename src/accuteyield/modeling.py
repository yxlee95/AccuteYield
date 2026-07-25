"""Model training and evaluation for match prediction tasks.

Compares multiple algorithms for two targets:
- Result classification: Logistic Regression, XGBoost, CatBoost (multi-class)
- Goals regression: Poisson, XGBoost, CatBoost regressors (count-based)

Features:
- Time-series cross-validation for model selection (4 folds within training period)
- Hyperparameter tuning via GridSearchCV on each fold
- Separate home-goals and away-goals models for interpretability
- Baseline comparisons (majority class for result, mean predictor for goals)
- One-hot encoding for team categories, standardization for numeric features
- Model artifact persistence: saves all trained models as pickle files
- Feature importance extraction: captures coefficient/importance from each model

"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from scipy.sparse import issparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier, XGBRegressor


FEATURE_COLUMNS = [
    "HomeTeam",
    "AwayTeam",
    "Week",
    "Round",
    "season_start_year",
    "month",
    "day_of_week",
    "is_weekend",
    "home_matches_before",
    "away_matches_before",
    "home_points_per_match",
    "away_points_per_match",
    "home_goal_diff_per_match",
    "away_goal_diff_per_match",
    "home_goals_for_per_match",
    "away_goals_for_per_match",
    "home_goals_against_per_match",
    "away_goals_against_per_match",
    "home_att_shots_for_per_match",
    "away_att_shots_for_per_match",
    "home_att_sot_for_per_match",
    "away_att_sot_for_per_match",
    "home_att_dangerous_attacks_per_match",
    "away_att_dangerous_attacks_per_match",
    "home_att_corner_kicks_per_match",
    "away_att_corner_kicks_per_match",
    "home_att_free_kicks_per_match",
    "away_att_free_kicks_per_match",
    "home_control_possession_per_match",
    "away_control_possession_per_match",
    "home_def_shots_against_per_match",
    "away_def_shots_against_per_match",
    "home_def_sot_against_per_match",
    "away_def_sot_against_per_match",
    "home_def_tackles_per_match",
    "away_def_tackles_per_match",
    "home_def_successful_tackles_per_match",
    "away_def_successful_tackles_per_match",
    "home_def_interceptions_per_match",
    "away_def_interceptions_per_match",
    "home_duels_aerials_won_per_match",
    "away_duels_aerials_won_per_match",
    "home_att_dribbles_per_match",
    "away_att_dribbles_per_match",
    "home_recent_points",
    "away_recent_points",
    "home_recent_goal_diff",
    "away_recent_goal_diff",
    "home_recent_att_sot_for",
    "away_recent_att_sot_for",
    "home_recent_att_corner_kicks",
    "away_recent_att_corner_kicks",
    "home_recent_att_free_kicks",
    "away_recent_att_free_kicks",
    "home_recent_def_sot_against",
    "away_recent_def_sot_against",
    "home_recent_possession_for",
    "away_recent_possession_for",
    "home_recent_def_tackles",
    "away_recent_def_tackles",
    "home_recent_def_successful_tackles",
    "away_recent_def_successful_tackles",
    "home_recent_def_interceptions",
    "away_recent_def_interceptions",
    "home_recent_duels_aerials_won",
    "away_recent_duels_aerials_won",
    "home_recent_att_dribbles",
    "away_recent_att_dribbles",
    "home_home_points_per_match",
    "away_away_points_per_match",
    "home_elo",
    "away_elo",
    "elo_diff",
    "home_rest_days",
    "away_rest_days",
    "home_promoted_this_season",
    "away_promoted_this_season",
]

TARGET_COLUMNS = ["Result", "TotalGoals", "HomeScore", "AwayScore"]


def _align_probability_columns(probabilities: np.ndarray, model_classes: np.ndarray, class_count: int) -> np.ndarray:
    """Align classifier probability columns to consistent class ordering.
    
    Args:
        probabilities: Output from predict_proba (shape: n_samples x n_classes_in_model)
        model_classes: Classes the model was trained on
        class_count: Total expected classes (including any absent from training)
    
    Returns:
        Array with shape (n_samples, class_count) where column i = P(class i).
    """
    aligned = np.zeros((probabilities.shape[0], class_count), dtype=float)
    for index, cls in enumerate(model_classes):
        aligned[:, int(cls)] = probabilities[:, index]
    return aligned


def _get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Extract feature names from ColumnTransformer with one-hot encoding.
    
    Args:
        preprocessor: Fitted ColumnTransformer with categorical and numeric transformers
        
    Returns:
        List of feature names in preprocessor output order.
    """
    feature_names = []
    for name, transformer, features in preprocessor.transformers_:
        if name == "categorical":
            onehot = transformer.named_steps["onehot"]
            cat_names = onehot.get_feature_names_out(features)
            feature_names.extend(cat_names)
        else:  # numeric
            feature_names.extend(features)
    return feature_names


def _extract_feature_importance(
    model: object,
    model_name: str,
    feature_names: list[str],
    task: str = "classification",
    classes: list[str] | None = None,
) -> pd.DataFrame:
    """Extract feature importance from trained model.
    
    Args:
        model: Trained model object (Logistic, XGBoost, CatBoost, or Poisson)
        model_name: Name of model (for identification)
        feature_names: List of input feature names
        task: 'classification' or 'regression'
        classes: For classification, list of class labels (for coefficient interpretation)
        
    Returns:
        DataFrame with feature names and importance scores (or coefficients).
    """
    if isinstance(model, LogisticRegression):
        if task == "classification" and model.coef_.shape[0] > 1:
            # Multi-class: average absolute coefficients across classes
            importance = np.abs(model.coef_).mean(axis=0)
        else:
            # Binary: use absolute coefficients
            importance = np.abs(model.coef_[0])
        return pd.DataFrame({
            "feature": feature_names,
            "importance": importance,
            "model": model_name,
        })
    elif isinstance(model, (XGBClassifier, XGBRegressor)):
        importance = model.feature_importances_
        return pd.DataFrame({
            "feature": feature_names,
            "importance": importance,
            "model": model_name,
        })
    elif isinstance(model, (CatBoostClassifier, CatBoostRegressor)):
        importance = model.get_feature_importance()
        return pd.DataFrame({
            "feature": feature_names,
            "importance": importance,
            "model": model_name,
        })
    elif isinstance(model, PoissonRegressor):
        importance = np.abs(model.coef_)
        return pd.DataFrame({
            "feature": feature_names,
            "importance": importance,
            "model": model_name,
        })
    else:
        return pd.DataFrame()


def _save_model_artifact(
    model: object,
    model_name: str,
    target_name: str,
    output_dir: Path,
) -> Path:
    """Save trained model to pickle file.
    
    Args:
        model: Trained model object
        model_name: Algorithm name (e.g., 'logistic_regression', 'xgboost')
        target_name: Target variable (e.g., 'result', 'total_goals')
        output_dir: Directory to save pickle file
        
    Returns:
        Path to saved pickle file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = f"model_{target_name}_{model_name}.pkl"
    filepath = output_dir / filename
    with open(filepath, "wb") as f:
        pickle.dump(model, f)
    return filepath


def _evaluate_regression_models(
    X_train_sparse,
    X_test_sparse,
    X_train_dense: np.ndarray,
    X_test_dense: np.ndarray,
    y_train: pd.Series,
    y_test: pd.Series,
    time_series_cv: TimeSeriesSplit,
) -> tuple[str, np.ndarray, dict[str, dict[str, object]], dict[str, np.ndarray]]:
    """Tune and evaluate Poisson, XGBoost, and CatBoost regressors via time-series CV.
    
    Args:
        X_train_sparse: Sparse feature matrix for training (one-hot encoded teams)
        X_test_sparse: Sparse feature matrix for testing
        X_train_dense: Dense feature matrix for training (for CatBoost)
        X_test_dense: Dense feature matrix for testing
        y_train: Target values (goals or score) for training
        y_test: Target values for testing (holdout evaluation)
        time_series_cv: TimeSeriesSplit object for cross-validation
    
    Returns:
        Tuple of (selected_model_name, selected_model_predictions, comparison_dict, all_predictions_dict)
        where selected model is chosen by best CV MAE.
    """
    comparison: dict[str, dict[str, object]] = {}
    predictions: dict[str, np.ndarray] = {}

    poisson_search = GridSearchCV(
        PoissonRegressor(max_iter=2000),
        param_grid={"alpha": [0.01, 0.1, 1.0, 3.0, 10.0]},
        scoring="neg_mean_absolute_error",
        cv=time_series_cv,
        n_jobs=1,
    )
    poisson_search.fit(X_train_sparse, y_train)
    poisson_pred = poisson_search.best_estimator_.predict(X_test_sparse)
    predictions["poisson"] = poisson_pred
    comparison["poisson"] = {
        "cv_mae": float(-poisson_search.best_score_),
        "best_params": poisson_search.best_params_,
        "mae": float(mean_absolute_error(y_test, poisson_pred)),
        "rmse": float(root_mean_squared_error(y_test, poisson_pred)),
    }

    xgb_reg_search = GridSearchCV(
        XGBRegressor(
            objective="reg:squarederror",
            eval_metric="rmse",
            random_state=42,
            n_jobs=1,
        ),
        param_grid={
            "n_estimators": [250, 400],
            "max_depth": [4, 6],
            "learning_rate": [0.05],
            "subsample": [0.9],
            "colsample_bytree": [0.9],
        },
        scoring="neg_mean_absolute_error",
        cv=time_series_cv,
        n_jobs=1,
    )
    xgb_reg_search.fit(X_train_sparse, y_train)
    xgb_reg_pred = xgb_reg_search.best_estimator_.predict(X_test_sparse)
    predictions["xgboost"] = xgb_reg_pred
    comparison["xgboost"] = {
        "cv_mae": float(-xgb_reg_search.best_score_),
        "best_params": xgb_reg_search.best_params_,
        "mae": float(mean_absolute_error(y_test, xgb_reg_pred)),
        "rmse": float(root_mean_squared_error(y_test, xgb_reg_pred)),
    }

    catboost_reg_search = GridSearchCV(
        CatBoostRegressor(loss_function="RMSE", random_seed=42, verbose=False),
        param_grid={
            "iterations": [300],
            "depth": [5, 7],
            "learning_rate": [0.05],
            "l2_leaf_reg": [3.0, 6.0],
        },
        scoring="neg_mean_absolute_error",
        cv=time_series_cv,
        n_jobs=1,
    )
    catboost_reg_search.fit(X_train_dense, y_train)
    catboost_reg_pred = catboost_reg_search.best_estimator_.predict(X_test_dense)
    predictions["catboost"] = catboost_reg_pred
    comparison["catboost"] = {
        "cv_mae": float(-catboost_reg_search.best_score_),
        "best_params": catboost_reg_search.best_params_,
        "mae": float(mean_absolute_error(y_test, catboost_reg_pred)),
        "rmse": float(root_mean_squared_error(y_test, catboost_reg_pred)),
    }

    selected_model = min(comparison, key=lambda model_name: comparison[model_name]["cv_mae"])
    return selected_model, predictions[selected_model], comparison, predictions


def fit_models(features: pd.DataFrame, output_dir: Path | None = None) -> tuple[dict[str, object], pd.DataFrame]:
    """Train and evaluate all models on engineered features.
    
    Steps:
    1. Split data: train on all seasons except latest, test on latest season
    2. Prepare features: one-hot encode teams, standardize numerics
    3. Encode targets: result class labels (H, D, A) and count values
    4. Fit and tune 3 result classifiers via time-series GridSearchCV
    5. Fit and tune 3 goals regressors (total, home, away) separately
    6. Evaluate on holdout test set
    7. Create predictions DataFrame with all model outputs and selected predictions
    8. Save model artifacts (pickle files) and extract feature importance
    
    Args:
        features: DataFrame from build_prematch_features with Result, TotalGoals, HomeScore, AwayScore
        output_dir: Optional directory to save model artifacts and feature importance CSVs
    
    Returns:
        Tuple of (metrics_dict, predictions_df) where:
        - metrics_dict contains model comparisons, best params, cv/holdout scores, baselines, artifact paths
        - predictions_df has predictions for each model plus selected predictions
    """
    if output_dir is None:
        output_dir = Path("outputs")

    latest_season = features["Season"].max()
    train_mask = features["Season"] != latest_season
    train_df = features.loc[train_mask].reset_index(drop=True)
    test_df = features.loc[~train_mask].reset_index(drop=True)

    categorical_features = ["HomeTeam", "AwayTeam"]
    numeric_features = [column for column in FEATURE_COLUMNS if column not in categorical_features]

    preprocess = ColumnTransformer(
        transformers=[
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
        ]
    )

    X_train_raw = train_df[FEATURE_COLUMNS]
    X_test_raw = test_df[FEATURE_COLUMNS]

    X_train = preprocess.fit_transform(X_train_raw)
    X_test = preprocess.transform(X_test_raw)

    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(train_df["Result"])
    y_test = label_encoder.transform(test_df["Result"])
    class_labels = label_encoder.classes_
    num_classes = int(len(class_labels))

    time_series_cv = TimeSeriesSplit(n_splits=4)
    logistic_search = GridSearchCV(
        LogisticRegression(
            max_iter=3000,
            multi_class="multinomial",
            class_weight="balanced",
            random_state=42,
        ),
        param_grid={"C": [0.1, 1.0, 3.0, 10.0]},
        scoring="accuracy",
        cv=time_series_cv,
        n_jobs=1,
    )

    xgb_search = GridSearchCV(
        XGBClassifier(
            objective="multi:softprob",
            num_class=num_classes,
            reg_lambda=1.0,
            random_state=42,
            eval_metric="mlogloss",
            n_jobs=1,
        ),
        param_grid={
            "n_estimators": [250, 400],
            "learning_rate": [0.05],
            "max_depth": [4, 6],
            "min_child_weight": [2],
            "subsample": [0.9],
            "colsample_bytree": [0.9],
        },
        scoring="accuracy",
        cv=time_series_cv,
        n_jobs=1,
    )

    catboost_search = GridSearchCV(
        CatBoostClassifier(loss_function="MultiClass", random_seed=42, verbose=False),
        param_grid={
            "iterations": [300],
            "learning_rate": [0.05],
            "depth": [5, 7],
            "l2_leaf_reg": [3.0, 6.0],
        },
        scoring="accuracy",
        cv=time_series_cv,
        n_jobs=1,
    )

    X_train_cat = X_train.toarray() if issparse(X_train) else np.asarray(X_train)
    X_test_cat = X_test.toarray() if issparse(X_test) else np.asarray(X_test)

    logistic_search.fit(X_train, y_train)
    xgb_search.fit(X_train, y_train)
    catboost_search.fit(X_train_cat, y_train)

    logistic_pred = logistic_search.best_estimator_.predict(X_test)
    logistic_prob = _align_probability_columns(
        logistic_search.best_estimator_.predict_proba(X_test),
        logistic_search.best_estimator_.classes_,
        num_classes,
    )

    xgb_pred = xgb_search.best_estimator_.predict(X_test)
    xgb_prob = _align_probability_columns(
        xgb_search.best_estimator_.predict_proba(X_test),
        xgb_search.best_estimator_.classes_,
        num_classes,
    )

    cat_pred = np.asarray(catboost_search.best_estimator_.predict(X_test_cat)).astype(int).reshape(-1)
    cat_prob = _align_probability_columns(
        np.asarray(catboost_search.best_estimator_.predict_proba(X_test_cat)),
        np.asarray(catboost_search.best_estimator_.classes_, dtype=int),
        num_classes,
    )

    result_models = {
        "logistic_regression": {
            "cv_accuracy": float(logistic_search.best_score_),
            "best_params": logistic_search.best_params_,
            "accuracy": float(accuracy_score(y_test, logistic_pred)),
            "macro_f1": float(f1_score(y_test, logistic_pred, average="macro")),
        },
        "xgboost": {
            "cv_accuracy": float(xgb_search.best_score_),
            "best_params": xgb_search.best_params_,
            "accuracy": float(accuracy_score(y_test, xgb_pred)),
            "macro_f1": float(f1_score(y_test, xgb_pred, average="macro")),
        },
        "catboost": {
            "cv_accuracy": float(catboost_search.best_score_),
            "best_params": catboost_search.best_params_,
            "accuracy": float(accuracy_score(y_test, cat_pred)),
            "macro_f1": float(f1_score(y_test, cat_pred, average="macro")),
        },
    }

    best_result_model_name = max(result_models, key=lambda model_name: result_models[model_name]["cv_accuracy"])

    model_predictions = {
        "logistic_regression": (logistic_pred, logistic_prob),
        "xgboost": (xgb_pred, xgb_prob),
        "catboost": (cat_pred, cat_prob),
    }
    best_result_pred_encoded, best_result_proba = model_predictions[best_result_model_name]

    selected_total_goals_model, goal_predictions, goals_model_comparison, goals_model_predictions = _evaluate_regression_models(
        X_train,
        X_test,
        X_train_cat,
        X_test_cat,
        train_df["TotalGoals"],
        test_df["TotalGoals"],
        time_series_cv,
    )

    selected_home_goals_model, home_goal_predictions, home_goals_model_comparison, _ = _evaluate_regression_models(
        X_train,
        X_test,
        X_train_cat,
        X_test_cat,
        train_df["HomeScore"],
        test_df["HomeScore"],
        time_series_cv,
    )

    selected_away_goals_model, away_goal_predictions, away_goals_model_comparison, _ = _evaluate_regression_models(
        X_train,
        X_test,
        X_train_cat,
        X_test_cat,
        train_df["AwayScore"],
        test_df["AwayScore"],
        time_series_cv,
    )

    majority_class_encoded = np.bincount(y_train).argmax()
    baseline_result_predictions = np.repeat(majority_class_encoded, len(test_df))
    mean_total_goals = float(train_df["TotalGoals"].mean())
    baseline_goal_predictions = np.repeat(mean_total_goals, len(test_df))
    mean_home_goals = float(train_df["HomeScore"].mean())
    mean_away_goals = float(train_df["AwayScore"].mean())
    baseline_home_goal_predictions = np.repeat(mean_home_goals, len(test_df))
    baseline_away_goal_predictions = np.repeat(mean_away_goals, len(test_df))

    prediction_frame = test_df[
        ["MatchID", "Season", "Date", "Time", "HomeTeam", "AwayTeam", "Result", "TotalGoals", "HomeScore", "AwayScore"]
    ].copy()
    prediction_frame["predicted_result_logistic"] = label_encoder.inverse_transform(logistic_pred)
    prediction_frame["predicted_result_xgboost"] = label_encoder.inverse_transform(xgb_pred)
    prediction_frame["predicted_result_catboost"] = label_encoder.inverse_transform(cat_pred)
    prediction_frame["predicted_result_model"] = best_result_model_name
    prediction_frame["predicted_result"] = label_encoder.inverse_transform(best_result_pred_encoded)
    prediction_frame["predicted_total_goals_poisson"] = goals_model_predictions["poisson"]
    prediction_frame["predicted_total_goals_xgboost"] = goals_model_predictions["xgboost"]
    prediction_frame["predicted_total_goals_catboost"] = goals_model_predictions["catboost"]
    prediction_frame["predicted_total_goals_model"] = selected_total_goals_model
    prediction_frame["predicted_total_goals"] = goal_predictions
    prediction_frame["predicted_home_goals_model"] = selected_home_goals_model
    prediction_frame["predicted_home_goals"] = home_goal_predictions
    prediction_frame["predicted_away_goals_model"] = selected_away_goals_model
    prediction_frame["predicted_away_goals"] = away_goal_predictions
    prediction_frame["predicted_total_goals_from_components"] = home_goal_predictions + away_goal_predictions
    for index, label in enumerate(class_labels):
        prediction_frame[f"prob_{label}"] = best_result_proba[:, index]

    selected_goals_stats = goals_model_comparison[selected_total_goals_model]
    selected_home_goals_stats = home_goals_model_comparison[selected_home_goals_model]
    selected_away_goals_stats = away_goals_model_comparison[selected_away_goals_model]

    # Extract feature names for importance extraction
    feature_names = _get_feature_names(preprocess)
    
    # Save model artifacts and extract feature importance
    model_artifacts_dir = output_dir / "model_artifacts"
    feature_importance_all = []
    artifact_paths = {}

    # Save result models and extract feature importance
    for model_name, search_obj in [
        ("logistic_regression", logistic_search),
        ("xgboost", xgb_search),
        ("catboost", catboost_search),
    ]:
        model_obj = search_obj.best_estimator_
        artifact_path = _save_model_artifact(model_obj, model_name, "result", model_artifacts_dir)
        artifact_paths[f"result_{model_name}"] = str(artifact_path)
        importance_df = _extract_feature_importance(model_obj, model_name, feature_names, task="classification", classes=class_labels)
        importance_df["target"] = "result"
        feature_importance_all.append(importance_df)

    metrics = {
        "holdout_season": latest_season,
        "train_matches": int(len(train_df)),
        "test_matches": int(len(test_df)),
        "result_model": {
            "selected_model": best_result_model_name,
            "selected_model_cv_accuracy": float(result_models[best_result_model_name]["cv_accuracy"]),
            "selected_model_accuracy": float(result_models[best_result_model_name]["accuracy"]),
            "selected_model_macro_f1": float(result_models[best_result_model_name]["macro_f1"]),
            "baseline_accuracy": float(accuracy_score(y_test, baseline_result_predictions)),
        },
        "result_model_comparison": result_models,
        "goals_model": {
            "selected_model": selected_total_goals_model,
            "selected_model_cv_mae": float(selected_goals_stats["cv_mae"]),
            "best_params": selected_goals_stats["best_params"],
            "mae": float(selected_goals_stats["mae"]),
            "rmse": float(selected_goals_stats["rmse"]),
            "baseline_mae": float(mean_absolute_error(test_df["TotalGoals"], baseline_goal_predictions)),
            "baseline_rmse": float(root_mean_squared_error(test_df["TotalGoals"], baseline_goal_predictions)),
            "model_comparison": goals_model_comparison,
        },
        "home_goals_model": {
            "selected_model": selected_home_goals_model,
            "selected_model_cv_mae": float(selected_home_goals_stats["cv_mae"]),
            "best_params": selected_home_goals_stats["best_params"],
            "mae": float(selected_home_goals_stats["mae"]),
            "rmse": float(selected_home_goals_stats["rmse"]),
            "baseline_mae": float(mean_absolute_error(test_df["HomeScore"], baseline_home_goal_predictions)),
            "baseline_rmse": float(root_mean_squared_error(test_df["HomeScore"], baseline_home_goal_predictions)),
            "model_comparison": home_goals_model_comparison,
        },
        "away_goals_model": {
            "selected_model": selected_away_goals_model,
            "selected_model_cv_mae": float(selected_away_goals_stats["cv_mae"]),
            "best_params": selected_away_goals_stats["best_params"],
            "mae": float(selected_away_goals_stats["mae"]),
            "rmse": float(selected_away_goals_stats["rmse"]),
            "baseline_mae": float(mean_absolute_error(test_df["AwayScore"], baseline_away_goal_predictions)),
            "baseline_rmse": float(root_mean_squared_error(test_df["AwayScore"], baseline_away_goal_predictions)),
            "model_comparison": away_goals_model_comparison,
        },
        "model_artifacts": artifact_paths,
    }
    
    # Save feature importance CSV if we have data
    if feature_importance_all:
        feature_importance_df = pd.concat(feature_importance_all, ignore_index=True)
        importance_path = output_dir / "feature_importance.csv"
        feature_importance_df.to_csv(importance_path, index=False)
        metrics["feature_importance_path"] = str(importance_path)
    
    return metrics, prediction_frame