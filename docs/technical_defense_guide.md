# Technical Defense Guide

## 1) Problem Framing

This project solves two related prediction tasks on English Premier League match data:

1. Match outcome classification: Home win (H), Draw (D), Away win (A).
2. Total goals regression: expected goals in a match.

The core business constraint is that post-match statistics (shots, possession, cards, etc.) are unavailable before kickoff, so they must not be used as model input for future prediction.

Key decision:

- We prioritize deployable pre-match prediction over inflated offline scores.


## 2) Data and Validation Strategy

Dataset profile:

- 2,660 rows
- 7 seasons (2017-2018 to 2023-2024)

Validation design:

- Train on older seasons and test on the latest season (2023-2024).
- Use TimeSeriesSplit for model selection inside training.

Why this was chosen:

- A random split would leak future seasonal patterns into train folds.
- Out-of-time validation better represents real forecasting conditions.


## 3) Leakage Control (Most Important Design Choice)

We explicitly avoid using match statistics that are created during or after the game.

Included input groups are pre-match only:

- Fixture context (teams, date context, week/round)
- Rolling performance from prior matches
- Home/away split form
- Elo-based strength
- Rest days

Why this matters:

- This prevents target leakage and overfitting to information not available at prediction time.
- It is a practical, production-aligned design.


## 4) Feature Engineering Logic

Major feature families and purpose:

1. Overall form:
- home_points_per_match, away_points_per_match
- Captures broad team performance level.

2. Venue-specific form:
- home_home_points_per_match, away_away_points_per_match
- Captures home advantage and away resilience patterns.

3. Recent momentum:
- recent points and recent goal difference windows
- Captures short-term trend effects.

4. Historical in-match style proxies (lagged only):
- attacking: shots, shots on target, dangerous attacks
- set-pieces: corner kicks and free kicks
- defending: shots on target conceded, shots conceded, tackles, successful tackles, interceptions
- control and duel profile: possession trends, aerials won
- ball progression: dribbles
- all derived from prior matches only, never from the match being predicted

5. Strength rating:
- home_elo, away_elo, elo_diff
- Captures relative strength and expectation gap.

6. Promotion/relegation status (NEW):
- home_promoted_this_season, away_promoted_this_season
- Binary flags for teams new to EPL
- Correctly identifies promoted teams: ~3 per season after first season
- First season (2017-2018) correctly has 0 promoted teams (no baseline)
- Feature importance: 0.025–0.029 for logistic regression

6. Schedule pressure:
- home_rest_days, away_rest_days
- Captures fatigue and recovery effects.

Critical distinction:

- home_points_per_match is overall points per game for the home team.
- home_home_points_per_match is points per game in home matches only.
- home_promoted_this_season is only 1 if team is new to EPL and in their first match

## 4.5) Promotion Detection Implementation

Logic implemented in features.py (lines 116-142):

1. Tracks teams by season using set of home teams per season
2. For each match, compares team to prior season's teams
3. Marks as promoted only if:
   - Team was NOT in prior season
   - Team has 0 matches played so far this season
   - Current season is NOT the first season (2017-2018)

Results after fix:
- 2017-2018: 0 promoted (first season, no baseline) ✓
- 2018-2019: 3 promoted (Fulham, Cardiff, Wolves) ✓
- 2019-2020: 3 promoted (Norwich, Sheffield United, Aston Villa) ✓
- 2020-2021: 3 promoted (Fulham, Leeds, West Brom) ✓
- 2021-2022: 3 promoted (Brentford, Watford, Norwich) ✓
- 2022-2023: 3 promoted ✓
- 2023-2024: 3 promoted ✓

Total: 18 promoted team appearances (down from false 28 before fix)


## 5) Data Quality Handling

Observed issues:

- Very low raw missingness (notably Round has one missing value).
- Expected engineered missingness appears in early-season lag features.

Handling method in model pipeline:

- Categorical imputation: most frequent
- Numeric imputation: median

Why this choice:

- Median is robust against skew and outliers.
- Most-frequent for categories is simple and stable for small missingness.


## 6) EDA Findings and What They Mean

What I generated:

- Missing-value summaries
- Outlier summaries (IQR)
- Correlation studies
- Per-feature plots (density, box, histogram, scatter)
- One-hot encoded category histograms
- Hypothesis tests

Important findings:

1. Strong signal for result direction exists in elo_diff.
2. Some engineered features are highly collinear (for example Week, Round, matches-before counts).
3. Goals signal is weaker than result signal using pre-match inputs only.

Interpretation:

- Classification should improve more than regression in this feature regime.
- Collinearity calls for pruning or regularization checks.


## 7) Model Choices and Why

Result models evaluated:

1. Logistic Regression (interpretable baseline)
2. XGBoost (nonlinear boosted trees)
3. CatBoost (boosting with strong tabular performance)

Goals model:

1. PoissonRegressor
2. XGBoost Regressor
3. CatBoost Regressor

Additional goals decomposition:

- Separate home-goals and away-goals model families are tuned and compared independently.
- Combined scoreline view can be recovered as home_pred + away_pred.

Baselines:

- Result baseline: majority class
- Goals baseline: constant mean predictor

Why these options were chosen:

- Logistic gives transparent linear baseline.
- XGBoost and CatBoost capture nonlinear interactions and are standard for tabular ML.
- Poisson gives a principled count-based baseline for goal targets.
- Home/away decomposition improves tactical interpretability and usually helps diagnose where errors come from.


## 8) Evaluation and Model Selection Rule

Metric definitions used in this project:

- baseline_accuracy (result task): accuracy from always predicting the most frequent result class in the training set, then evaluating on the latest-season holdout set.
- holdout accuracy / holdout mae: final metric measured on the unseen latest-season test split after model selection is complete.
- cv_accuracy / cv_mae: average cross-validation score across time-ordered folds inside the training period only; used for tuning and model selection.

Result task metrics:

- cv_accuracy (model selection stability on train folds)
- holdout accuracy (final correctness on latest season)
- macro_f1 (class-balance aware quality)

Selection rule used in code:

- Choose model with highest cv_accuracy among Logistic, XGBoost, CatBoost.

Hyperparameter tuning status:

- Result models: all three are tuned via time-series cross-validation.
- Goals models (total/home/away): Poisson, XGBoost Regressor, and CatBoost Regressor are tuned via time-series cross-validation.

Current observed outcome:

- CatBoost selected by cv_accuracy and achieved best holdout accuracy among the three.
- Logistic has stronger macro_f1 than CatBoost in the current run.

Critical-thinking note:

- If business objective is pure hit-rate, CatBoost is preferred.
- If class balance fairness is prioritized, macro_f1 might justify choosing Logistic or recalibrating selection criteria.


## 9) Why Goals Improvement is Small

Observed:

- Goals model beats mean baseline only slightly.

Reasonable explanation:

- Total goals are inherently noisy.
- Pre-match-only inputs contain less direct signal than in-game performance stats.
- Stronger gains usually require richer external pre-match inputs (injuries, lineups, odds, xG history).


## 10) Alternatives Considered and Tradeoffs

Alternative A: Use post-match statistics as features

- Pros: likely higher offline metrics
- Rejected because: leaks information unavailable before kickoff

Alternative B: Random train/test split

- Pros: easier implementation
- Rejected because: unrealistic temporal leakage risk

Alternative C: One model for total goals only

- Pros: simpler
- Rejected because: client needs match result predictions too

Alternative D: Select result model by macro_f1 instead of cv_accuracy

- Pros: better class-balance behavior
- Not default currently; can be switched if business metric changes


## 11) Limitations (Be Explicit)

1. No external contextual features (injuries, odds, lineup quality).
2. Single-league scope with seasonal promotions/relegations introduces distribution shifts.
3. Goals model likely underpowered with current feature richness.
4. Feature space is larger after adding lagged in-match proxies; tuning costs and runtime increase.


## 12) Next Iterations (Practical)

1. Add calibrated probability outputs for result model.
2. Run walk-forward backtesting across multiple rolling windows.
3. Try separate home-goals and away-goals models, then derive total goals and result probabilities.
4. Add external pre-match features and compare lift.
5. Prune or regularize highly collinear engineered features.


## 13) Reproducibility Commands

From project root:

1. Install:
   - python -m pip install -e .[dev]
2. Run tests:
   - python -m pytest
3. Train models:
   - python scripts/train_models.py
4. Run EDA:
   - python scripts/run_eda.py


## 14) Short Oral Defense Script

Use this structure in presentation:

1. Problem and constraint:
   - We must predict before kickoff, so we excluded post-match statistics to avoid leakage.
2. Method:
   - Built pre-match engineered features (form, venue splits, Elo, rest) and used time-aware validation.
3. Results:
   - Compared Logistic, XGBoost, CatBoost; selected CatBoost by CV accuracy for result task.
   - Goals model slightly outperformed mean baseline using Poisson regression.
4. Critical evaluation:
   - Discussed accuracy vs macro_f1 tradeoff and identified limitations.
5. Improvement path:
   - External pre-match data, better calibration, walk-forward validation, and two-stage goals modeling.


## 15) Likely Reviewer Questions and Suggested Answers

Q1: Why not use shots/possession?

- They are generated during the match and unavailable pre-match, so using them causes leakage.

Q2: Why choose CatBoost if macro_f1 is lower than Logistic?

- Current selection rule optimizes CV accuracy (business hit-rate orientation). If balanced class performance is preferred, we can switch model selection criterion to macro_f1.

Q3: Is the model production-ready?

- It is structurally production-aligned (no leakage, reproducible pipeline), but expected lift can improve with richer external pre-match data and calibration.

Q4: What does baseline mean for goals?

- Constant mean predictor: always predicts the training-set average goals for every test match.

Q5: How do you handle newly promoted teams?

- Elo initialization and regression-to-mean across seasons help stabilize team strength priors under league turnover.