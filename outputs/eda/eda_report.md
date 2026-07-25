# EDA Report

## Dataset Coverage
- Rows: 2660
- Columns: 73
- Seasons: 7

## Missing Values
Top missing columns in raw data (count > 0):
- Round: 1 (0.04%)

## Outlier Study (IQR Rule)
Top raw numeric columns by outlier percentage:
- AwaySubstitutions: 664 (24.96%)
- HomeSubstitutions: 659 (24.77%)
- AwayHitThePost: 562 (21.13%)
- HomeYellowCards: 234 (8.80%)
- HomeScore: 231 (8.68%)
- HomeAssists: 221 (8.31%)
- AwayAssists: 171 (6.43%)
- AwayRedCards: 164 (6.17%)
- HomeRedCards: 139 (5.23%)
- AwayCornerKicks: 100 (3.76%)

## Feature Generation and One-Hot Encoding
- Engineered feature rows: 2660
- Total engineered features: 78 (76 original + 2 promotion/relegation flags)
- One-hot encoded matrix shape: 2660 x 60
- One-hot density: 0.033333
- HomeTeam categories: 30
- AwayTeam categories: 30

**Promotion/Relegation Features Added**:
- `home_promoted_this_season`: 1 if home team is new to EPL, 0 otherwise
- `away_promoted_this_season`: 1 if away team is new to EPL, 0 otherwise
- Detected correctly: 18 total promoted team appearances across 7 seasons (~3 per season after first season)

## Correlation Study
Strongest correlations with target variables:
- TotalGoals top correlations:
  - home_elo: 0.1266
  - home_goals_for_per_match: 0.1190
  - home_goal_diff_per_match: 0.1158
  - home_att_sot_for_per_match: 0.1070
  - home_att_shots_for_per_match: 0.1064
  - home_points_per_match: 0.1037
  - home_recent_att_sot_for: 0.1022
  - home_home_points_per_match: 0.0942
  - home_promoted_this_season: 0.0254
  - away_promoted_this_season: 0.0293
- ResultCode top correlations:
  - elo_diff: 0.4025
  - home_elo: 0.3037
  - away_elo: -0.2774
  - away_goal_diff_per_match: -0.2545
  - home_goal_diff_per_match: 0.2485
  - home_goals_for_per_match: 0.2398
  - home_points_per_match: 0.2311
  - home_att_sot_for_per_match: 0.2259

Highly collinear engineered feature pairs (|corr| >= 0.80):
- home_matches_before vs away_matches_before: 0.9984
- Week vs home_matches_before: 0.9850
- Week vs away_matches_before: 0.9849
- Round vs home_matches_before: 0.9780
- Round vs away_matches_before: 0.9780
- Week vs Round: 0.9609
- home_control_possession_per_match vs home_recent_possession_for: 0.9509
- away_control_possession_per_match vs away_recent_possession_for: 0.9502
- away_def_successful_tackles_per_match vs away_def_interceptions_per_match: 0.9243
- home_def_successful_tackles_per_match vs home_def_interceptions_per_match: 0.9181
- home_def_successful_tackles_per_match vs home_recent_def_successful_tackles: 0.9177
- home_def_successful_tackles_per_match vs away_def_successful_tackles_per_match: 0.9171
- away_def_successful_tackles_per_match vs away_recent_def_successful_tackles: 0.9167
- home_def_tackles_per_match vs home_recent_def_tackles: 0.9160
- away_def_tackles_per_match vs away_recent_def_tackles: 0.9148

## Hypothesis Testing
- Kruskal-Wallis: TotalGoals differs across match result groups (H/D/A) | statistic=148.1258, p=6.83727e-33, decision=Reject H0
- Mann-Whitney U (one-sided): elo_diff is greater for home wins than non-home wins | statistic=1244425.5000, p=8.38567e-79, decision=Reject H0
- Wilcoxon signed-rank: home_rest_days and away_rest_days have equal distribution | statistic=660909.0000, p=0.772602, decision=Fail to reject H0

## Visual Diagnostics
Saved plot folders:
- numeric_density: 76 plots
- numeric_boxplot: 76 plots
- numeric_histogram: 76 plots
- numeric_scatter_total_goals: 75 plots
- numeric_scatter_result_code: 76 plots
- encoded_histogram: 60 plots
- correlation: 1 plots
- raw_missing: 1 plots
- raw_outlier: 10 plots

## Output Artifacts
- raw_missing_values.csv
- raw_outlier_iqr_summary.csv
- raw_numeric_summary.csv
- engineered_features_full.csv
- engineered_model_input_full.csv
- engineered_missing_values.csv
- engineered_outlier_iqr_summary.csv
- engineered_numeric_summary.csv
- one_hot_summary.json
- engineered_correlation_matrix.csv
- engineered_target_correlations.csv
- engineered_high_feature_correlations.csv
- hypothesis_tests.csv
- one_hot_encoded_features.csv
- figures/numeric_density/*.png
- figures/numeric_boxplot/*.png
- figures/numeric_histogram/*.png
- figures/numeric_scatter_total_goals/*.png
- figures/numeric_scatter_result_code/*.png
- figures/encoded_histogram/*.png
- figures/correlation/*.png
- figures/raw_missing/*.png
- figures/raw_outlier/*.png

## Additional Generated Artifacts
- `outputs/model_summary.json`: Model metrics, hyperparameters, CV/holdout scores
- `outputs/match_predictions_latest_season_*.csv`: Per-match predictions on 2023-2024 holdout
- `outputs/model_artifacts/*.pkl`: Trained models (logistic_regression, xgboost, catboost)
- `outputs/feature_importance.csv`: Feature importance rankings across all models (393 entries)