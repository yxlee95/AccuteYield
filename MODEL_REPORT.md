# English Premier League Match Prediction Report

## Objective

Build a prediction workflow for English Premier League matches that avoids data leakage from post-match statistics. The delivered solution trains two models:

- Match result classification: `Home win / Draw / Away win`
- Total goals regression: expected total goals in the match

The script explicitly excludes current-match statistics such as shots, possession, tackles, corners, cards, and similar fields. Those columns are present in the dataset only after a match has been played, so using them for prediction would overfit and would not be deployable for future fixtures.

## Data Used

- Source file: `AccuteYield_master_data.csv`
- Total rows: `2,660`
- Seasons covered: `2017-2018` through `2023-2024`
- Holdout design: train on `2017-2018` to `2022-2023`, test on `2023-2024`

This chronological split is important because a random split would leak future information into the training set.

## Model Concept

The model does not rely on post-match statistics. Instead, it creates pre-match features from information that would already be known before kickoff.

### Pre-match features used

- Home team and away team identity
- Week and round of the season
- Calendar effects such as month, day of week, and weekend indicator
- Team form before the match:
  - matches played so far in the season
  - points per match
  - goals for per match
  - goals against per match
  - goal difference per match
  - recent points across the last 5 matches
  - recent goal difference across the last 5 matches
  - home-only points per match for the home side
  - away-only points per match for the away side
- Rest days since each team's previous match
- Pre-match Elo ratings and Elo difference

### Why this works

This setup approximates team strength and momentum using only prior results. It is much closer to what is available in a real forecasting setting than raw in-game match statistics.

### Handling promoted and relegated teams

Three teams change each season. The solution handles that by:

- resetting season-to-date form statistics at the start of each new season
- carrying Elo forward with regression back toward league average
- allowing unseen teams to start with neutral priors instead of failing

This is a reasonable way to manage promoted teams when there is limited historical EPL data for them.

## Modeling Steps

1. Load and sort matches chronologically using match date and kickoff time.
2. For each fixture, generate features from prior matches only.
3. Split the data chronologically so the latest season is a true out-of-time test set.
4. Train two models:
   - Multinomial logistic regression for match result
   - Poisson regression for total goals
5. Tune hyperparameters with time-series cross-validation on the training data.
6. Score the final models on the 2023-2024 holdout season.

## Results

Holdout season: `2023-2024`

### Match result model

- Accuracy: `0.4974`
- Macro F1: `0.4795`
- Baseline accuracy: `0.4605`

Interpretation: the result model beats a naive majority-class baseline by about `3.7` percentage points. That is a real improvement, although still modest. Soccer match results are noisy, so this level is plausible for a lightweight pre-match model.

### Total goals model

- MAE: `1.3811`
- RMSE: `1.7242`
- Baseline MAE: `1.3905`
- Baseline RMSE: `1.7328`

Interpretation: the goals model improves slightly over predicting the historical average total goals every time. The gain is small, which suggests total goals are harder to predict with this feature set alone.

## Conclusions And Findings

### What worked

- The leakage-safe feature engineering approach is valid and deployable.
- Pre-match form, rest, and Elo features carry useful signal for the result task.
- A chronological holdout gives a more honest estimate of production performance.

### What did not work as strongly

- The total goals model only slightly outperformed baseline.
- Without richer pre-match inputs such as betting odds, injuries, lineups, or external team ratings, there is limited signal for exact goal counts.

## Model Artifacts & Feature Importance

**New in Current Implementation**:
- All trained result models (Logistic, XGBoost, CatBoost) are saved as pickle files in `outputs/model_artifacts/` for inference
- Feature importance extracted and saved to `outputs/feature_importance.csv` with 393 entries across all models
- Promotion/relegation features correctly detected: 18 promoted team appearances across all seasons (3 per season after first season)
- All tests passing: 2/2 test cases validate feature pipeline and metrics generation

## Potential Optimization

1. Replace linear models with gradient-boosted trees such as XGBoost, LightGBM, or CatBoost. Already implemented
2. Add rolling windows at multiple horizons such as last 3, 5, and 10 matches.
3. Include separate attack and defense strength ratings for home and away contexts.
4. Use external pre-match data:
   - bookmaker odds
   - injuries and suspensions
   - expected goals from past matches
   - squad market value or wage proxies
5. Use a bivariate goal model to predict home goals and away goals separately, then derive result probabilities.
6. Calibrate predicted probabilities for the result model.
7. Use walk-forward backtesting over multiple seasons rather than one holdout season.

## Predicting Future Matches With Limited Data

If post-match statistics are unavailable, the best approach is to rely on lagged information only.

### Recommended production feature groups

- Team identity
- Venue: home vs away
- Season and matchweek
- Rolling form from previous matches only
- Elo or power ratings
- Rest days and fixture congestion
- Previous season carry-over features
- Optional external signals like betting odds and injuries

### For newly promoted teams

Use neutral or partially informed priors, for example:

- start Elo near league average and adjust after each match
- import prior-season Championship performance if available
- shrink early-season estimates heavily until enough EPL matches are observed

### Practical production workflow

1. Before each round, update team states using matches already completed.
2. Create features for upcoming fixtures from those updated team states.
3. Score each fixture with the trained result and goals models.
4. Retrain periodically as new results arrive.

## Files Delivered

- `scripts/train_models.py`: end-to-end modeling script
- `outputs/model_summary.json`: saved evaluation metrics
- `outputs/match_predictions_latest_season_*.csv`: holdout predictions for the latest season
- `outputs/model_artifacts/*.pkl`: trained result models (logistic_regression, xgboost, catboost)
- `outputs/feature_importance.csv`: feature rankings for all models

## Overall Assessment

For this dataset, the result classification model is the stronger deliverable. It uses only realistic pre-match information and shows measurable improvement over baseline. The goals model is usable as a benchmark, but it would benefit more from additional pre-match data or a more expressive modeling approach.