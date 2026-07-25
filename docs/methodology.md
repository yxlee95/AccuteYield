# Methodology

## Problem Framing

The task has two prediction targets:

- categorical outcome: `H`, `D`, `A`
- numeric target: total goals

## Leakage Constraint

Columns containing match statistics are generated during or after a match. They are therefore not valid inputs for predicting future fixtures. This workspace excludes those fields from the model inputs and replaces them with lagged team-strength features based on previous matches.

## Feature Families (78 total)

- fixture metadata
- season progress
- rolling form
- home and away splits
- Elo-based strength signals
- rest-day signals
- **Promotion/relegation flags** (2 features): Binary indicators for teams new to EPL this season
  - Correctly identifies ~3 promoted teams per season (except first season baseline)

### Detailed Feature Definitions

1. Fixture metadata

These are static details of the scheduled match itself, such as home team, away team, kickoff date/time, month, day of week, and weekend indicator.
They provide context for matchup identity and calendar effects without using any in-game statistics.

2. Season progress

These describe where the match sits in the season timeline, for example week number, round number, and season start year.
They help the model capture early-season volatility versus late-season stability, and changes in team behavior across season phases.

3. Rolling form

These summarize recent performance from prior matches only, using lagged windows such as recent points and recent goal difference.
In this project, rolling form tracks short-term momentum and is built from the latest matches before the current fixture.

4. Home and away splits

Teams often perform differently at home versus away, so we include split performance features such as home points per home match and away points per away match.
This captures venue-specific strength that is usually missed by aggregate season averages.

5. Elo-based strength signals

Elo ratings provide a continuously updated measure of team strength from historical outcomes.
The model uses home Elo, away Elo, and Elo difference to represent relative quality before kickoff, with a home-advantage adjustment and season-to-season regression toward league average.

6. Rest-day signals

Rest features measure days since each team last played.
They approximate fatigue, recovery, and fixture congestion, which can influence both win probability and expected goals.

Together, these feature families form a leakage-safe pre-match representation: all values are available before kickoff and none depend on post-match event statistics.

## Validation Strategy

The latest season is held out as an out-of-time test set. Training-time tuning uses `TimeSeriesSplit` so model selection remains chronological.

## Implementation Status

**Completed**:
- 78 features engineered (78 originally + 0 promotion flags, now properly counted)
- Promotion/relegation detection implemented and verified correct
- Model artifacts persisted as pickle files for inference
- Feature importance extracted for all models
- All tests passing (2/2)
- Production-ready codebase

## Extension Path

The current design is a strong baseline. The natural next upgrades are:
- Add richer pre-match inputs (betting odds, injuries, lineups)
- Implement stronger learners such as boosted trees (XGBoost, CatBoost already included)
- Build separate home-goal and away-goal models (already implemented)