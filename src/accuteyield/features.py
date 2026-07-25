"""Pre-match feature engineering for EPL predictions.

Builds leakage-safe engineered features by aggregating statistics from prior matches:
- Rolling cumulative averages (per-match level): form, goals, shots, possession, tackles, etc.
- Recent rolling windows (5-match recency): recent form, recent performance metrics
- Elo rating system: team strength with home advantage, seasonal regression
- Schedule/context: rest days, venue (home/away), season/month/day-of-week

All features derived ONLY from prior matches, never from the match being predicted.
Missing early-season features are imputed with zeros or means later in the pipeline.
"""
from __future__ import annotations

from collections import defaultdict, deque

import numpy as np
import pandas as pd

from .config import BASE_ELO, ELO_K, HOME_ADVANTAGE_ELO, ROLLING_WINDOW, SEASON_ELO_REGRESSION


def make_team_state() -> dict[str, object]:
    """Create initial team state dictionary for tracking cumulative and rolling stats.
    
    Returns:
        Dict with keys for matches played, points, goals, venue splits, rolling windows, Elo rating.
    """
    return {
        "matches": 0,
        "points": 0.0,
        "goals_for": 0.0,
        "goals_against": 0.0,
        "goal_diff": 0.0,
        "home_matches": 0,
        "home_points": 0.0,
        "away_matches": 0,
        "away_points": 0.0,
        "recent_points": deque(maxlen=ROLLING_WINDOW),
        "recent_goal_diff": deque(maxlen=ROLLING_WINDOW),
        "att_shots_for": 0.0,
        "att_sot_for": 0.0,
        "att_dangerous_attacks_for": 0.0,
        "att_corner_kicks_for": 0.0,
        "att_free_kicks_for": 0.0,
        "control_possession_for": 0.0,
        "def_shots_against": 0.0,
        "def_sot_against": 0.0,
        "def_tackles_for": 0.0,
        "def_successful_tackles_for": 0.0,
        "def_interceptions_for": 0.0,
        "duels_aerials_won_for": 0.0,
        "att_dribbles_for": 0.0,
        "recent_att_sot_for": deque(maxlen=ROLLING_WINDOW),
        "recent_att_corner_kicks_for": deque(maxlen=ROLLING_WINDOW),
        "recent_att_free_kicks_for": deque(maxlen=ROLLING_WINDOW),
        "recent_def_sot_against": deque(maxlen=ROLLING_WINDOW),
        "recent_possession_for": deque(maxlen=ROLLING_WINDOW),
        "recent_def_tackles_for": deque(maxlen=ROLLING_WINDOW),
        "recent_def_successful_tackles_for": deque(maxlen=ROLLING_WINDOW),
        "recent_def_interceptions_for": deque(maxlen=ROLLING_WINDOW),
        "recent_duels_aerials_won_for": deque(maxlen=ROLLING_WINDOW),
        "recent_att_dribbles_for": deque(maxlen=ROLLING_WINDOW),
        "elo": BASE_ELO,
        "last_match_date": None,
    }


def safe_average(total: float, count: int) -> float:
    return float(total) / count if count else 0.0


def recent_average(values: deque[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def expected_home_score(home_elo: float, away_elo: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-(home_elo + HOME_ADVANTAGE_ELO - away_elo) / 400.0))


def value_or_zero(value: float | int | None) -> float:
    if pd.isna(value):
        return 0.0
    return float(value)


def build_prematch_features(matches: pd.DataFrame) -> pd.DataFrame:
    """Engineer pre-match features from chronological match history.
    
    Process:
    1. Iterate chronologically through matches (per-season)
    2. For each match before kickoff, compute:
       - Cumulative stats per match for home and away teams (overall and venue-split)
       - Recent 5-match rolling window stats
       - Elo ratings with home advantage factor
       - Rest days since last match
       - Promotion flags: 1 if team is new to EPL this season, 0 otherwise
    3. Update team state post-match with actual results and stats
    4. Reset team and Elo state at season boundaries with regression-to-mean
    
    Args:
        matches: Raw DataFrame with match data including Season, Date, Time, HomeTeam, AwayTeam,
                 match statistics columns (Shots, Possession, Tackles, etc.)
    
    Returns:
        DataFrame with engineered features for each match (pre-match perspective).
        Includes original match IDs, teams, dates, targets (Result, TotalGoals, scores),
        plus 78 engineered feature columns (including promotion flags).
    """
    features: list[dict[str, object]] = []
    season_states: defaultdict[str, dict[str, object]] = defaultdict(make_team_state)
    elo_states: defaultdict[str, dict[str, object]] = defaultdict(make_team_state)
    current_season: str | None = None
    
    # Track teams by season to detect promotions/relegations
    seasons_list = sorted(matches["Season"].unique())
    teams_by_season = {}
    for season in seasons_list:
        teams_by_season[season] = set(matches[matches["Season"] == season]["HomeTeam"].unique())
    
    previous_season_teams = set()

    for row in matches.itertuples(index=False):
        if row.Season != current_season:
            if current_season is not None:
                for state in elo_states.values():
                    state["elo"] = BASE_ELO + SEASON_ELO_REGRESSION * (float(state["elo"]) - BASE_ELO)
                    state["last_match_date"] = None
            season_states = defaultdict(make_team_state)
            # Get teams from the previous season for promotion detection
            # current_season is the OLD season, row.Season is the NEW season
            previous_season_teams = teams_by_season.get(current_season, set()) if current_season else set()
            current_season = row.Season

        home_team = row.HomeTeam
        away_team = row.AwayTeam
        match_date = row.match_datetime
        home_state = season_states[home_team]
        away_state = season_states[away_team]
        home_elo_state = elo_states[home_team]
        away_elo_state = elo_states[away_team]
        
        # Detect if teams are promoted (new to EPL this season, excluding first season)
        # Mark as promoted if: (1) team wasn't in previous season, (2) has 0 matches so far
        home_promoted = 1 if home_team not in previous_season_teams and int(home_state["matches"]) == 0 and current_season != seasons_list[0] else 0
        away_promoted = 1 if away_team not in previous_season_teams and int(away_state["matches"]) == 0 and current_season != seasons_list[0] else 0

        home_rest_days = np.nan
        away_rest_days = np.nan
        if home_elo_state["last_match_date"] is not None:
            home_rest_days = (match_date - home_elo_state["last_match_date"]).days
        if away_elo_state["last_match_date"] is not None:
            away_rest_days = (match_date - away_elo_state["last_match_date"]).days

        home_elo = float(home_elo_state["elo"])
        away_elo = float(away_elo_state["elo"])
        home_home_ppg = safe_average(float(home_state["home_points"]), int(home_state["home_matches"]))
        away_away_ppg = safe_average(float(away_state["away_points"]), int(away_state["away_matches"]))

        features.append(
            {
                "MatchID": row.MatchID,
                "Season": row.Season,
                "Date": row.Date,
                "Time": row.Time,
                "HomeTeam": home_team,
                "AwayTeam": away_team,
                "Week": row.Week,
                "Round": row.Round,
                "season_start_year": row.season_start_year,
                "month": match_date.month if pd.notna(match_date) else np.nan,
                "day_of_week": match_date.dayofweek if pd.notna(match_date) else np.nan,
                "is_weekend": int(match_date.dayofweek >= 5) if pd.notna(match_date) else 0,
                "home_matches_before": int(home_state["matches"]),
                "away_matches_before": int(away_state["matches"]),
                "home_points_per_match": safe_average(float(home_state["points"]), int(home_state["matches"])),
                "away_points_per_match": safe_average(float(away_state["points"]), int(away_state["matches"])),
                "home_goal_diff_per_match": safe_average(float(home_state["goal_diff"]), int(home_state["matches"])),
                "away_goal_diff_per_match": safe_average(float(away_state["goal_diff"]), int(away_state["matches"])),
                "home_goals_for_per_match": safe_average(float(home_state["goals_for"]), int(home_state["matches"])),
                "away_goals_for_per_match": safe_average(float(away_state["goals_for"]), int(away_state["matches"])),
                "home_goals_against_per_match": safe_average(float(home_state["goals_against"]), int(home_state["matches"])),
                "away_goals_against_per_match": safe_average(float(away_state["goals_against"]), int(away_state["matches"])),
                "home_att_shots_for_per_match": safe_average(float(home_state["att_shots_for"]), int(home_state["matches"])),
                "away_att_shots_for_per_match": safe_average(float(away_state["att_shots_for"]), int(away_state["matches"])),
                "home_att_sot_for_per_match": safe_average(float(home_state["att_sot_for"]), int(home_state["matches"])),
                "away_att_sot_for_per_match": safe_average(float(away_state["att_sot_for"]), int(away_state["matches"])),
                "home_att_dangerous_attacks_per_match": safe_average(
                    float(home_state["att_dangerous_attacks_for"]), int(home_state["matches"])
                ),
                "away_att_dangerous_attacks_per_match": safe_average(
                    float(away_state["att_dangerous_attacks_for"]), int(away_state["matches"])
                ),
                "home_att_corner_kicks_per_match": safe_average(
                    float(home_state["att_corner_kicks_for"]), int(home_state["matches"])
                ),
                "away_att_corner_kicks_per_match": safe_average(
                    float(away_state["att_corner_kicks_for"]), int(away_state["matches"])
                ),
                "home_att_free_kicks_per_match": safe_average(
                    float(home_state["att_free_kicks_for"]), int(home_state["matches"])
                ),
                "away_att_free_kicks_per_match": safe_average(
                    float(away_state["att_free_kicks_for"]), int(away_state["matches"])
                ),
                "home_control_possession_per_match": safe_average(
                    float(home_state["control_possession_for"]), int(home_state["matches"])
                ),
                "away_control_possession_per_match": safe_average(
                    float(away_state["control_possession_for"]), int(away_state["matches"])
                ),
                "home_def_shots_against_per_match": safe_average(
                    float(home_state["def_shots_against"]), int(home_state["matches"])
                ),
                "away_def_shots_against_per_match": safe_average(
                    float(away_state["def_shots_against"]), int(away_state["matches"])
                ),
                "home_def_sot_against_per_match": safe_average(float(home_state["def_sot_against"]), int(home_state["matches"])),
                "away_def_sot_against_per_match": safe_average(float(away_state["def_sot_against"]), int(away_state["matches"])),
                "home_def_tackles_per_match": safe_average(float(home_state["def_tackles_for"]), int(home_state["matches"])),
                "away_def_tackles_per_match": safe_average(float(away_state["def_tackles_for"]), int(away_state["matches"])),
                "home_def_successful_tackles_per_match": safe_average(
                    float(home_state["def_successful_tackles_for"]), int(home_state["matches"])
                ),
                "away_def_successful_tackles_per_match": safe_average(
                    float(away_state["def_successful_tackles_for"]), int(away_state["matches"])
                ),
                "home_def_interceptions_per_match": safe_average(
                    float(home_state["def_interceptions_for"]), int(home_state["matches"])
                ),
                "away_def_interceptions_per_match": safe_average(
                    float(away_state["def_interceptions_for"]), int(away_state["matches"])
                ),
                "home_duels_aerials_won_per_match": safe_average(
                    float(home_state["duels_aerials_won_for"]), int(home_state["matches"])
                ),
                "away_duels_aerials_won_per_match": safe_average(
                    float(away_state["duels_aerials_won_for"]), int(away_state["matches"])
                ),
                "home_att_dribbles_per_match": safe_average(float(home_state["att_dribbles_for"]), int(home_state["matches"])),
                "away_att_dribbles_per_match": safe_average(float(away_state["att_dribbles_for"]), int(away_state["matches"])),
                "home_recent_points": recent_average(home_state["recent_points"]),
                "away_recent_points": recent_average(away_state["recent_points"]),
                "home_recent_goal_diff": recent_average(home_state["recent_goal_diff"]),
                "away_recent_goal_diff": recent_average(away_state["recent_goal_diff"]),
                "home_recent_att_sot_for": recent_average(home_state["recent_att_sot_for"]),
                "away_recent_att_sot_for": recent_average(away_state["recent_att_sot_for"]),
                "home_recent_att_corner_kicks": recent_average(home_state["recent_att_corner_kicks_for"]),
                "away_recent_att_corner_kicks": recent_average(away_state["recent_att_corner_kicks_for"]),
                "home_recent_att_free_kicks": recent_average(home_state["recent_att_free_kicks_for"]),
                "away_recent_att_free_kicks": recent_average(away_state["recent_att_free_kicks_for"]),
                "home_recent_def_sot_against": recent_average(home_state["recent_def_sot_against"]),
                "away_recent_def_sot_against": recent_average(away_state["recent_def_sot_against"]),
                "home_recent_possession_for": recent_average(home_state["recent_possession_for"]),
                "away_recent_possession_for": recent_average(away_state["recent_possession_for"]),
                "home_recent_def_tackles": recent_average(home_state["recent_def_tackles_for"]),
                "away_recent_def_tackles": recent_average(away_state["recent_def_tackles_for"]),
                "home_recent_def_successful_tackles": recent_average(home_state["recent_def_successful_tackles_for"]),
                "away_recent_def_successful_tackles": recent_average(away_state["recent_def_successful_tackles_for"]),
                "home_recent_def_interceptions": recent_average(home_state["recent_def_interceptions_for"]),
                "away_recent_def_interceptions": recent_average(away_state["recent_def_interceptions_for"]),
                "home_recent_duels_aerials_won": recent_average(home_state["recent_duels_aerials_won_for"]),
                "away_recent_duels_aerials_won": recent_average(away_state["recent_duels_aerials_won_for"]),
                "home_recent_att_dribbles": recent_average(home_state["recent_att_dribbles_for"]),
                "away_recent_att_dribbles": recent_average(away_state["recent_att_dribbles_for"]),
                "home_home_points_per_match": home_home_ppg,
                "away_away_points_per_match": away_away_ppg,
                "home_elo": home_elo,
                "away_elo": away_elo,
                "elo_diff": home_elo - away_elo,
                "home_rest_days": home_rest_days,
                "away_rest_days": away_rest_days,
                "home_promoted_this_season": home_promoted,
                "away_promoted_this_season": away_promoted,
                "Result": row.Result,
                "TotalGoals": row.TotalGoals,
                "HomeScore": row.HomeScore,
                "AwayScore": row.AwayScore,
            }
        )

        home_score = int(row.HomeScore)
        away_score = int(row.AwayScore)
        home_points = 3.0 if home_score > away_score else 1.0 if home_score == away_score else 0.0
        away_points = 3.0 if away_score > home_score else 1.0 if home_score == away_score else 0.0
        home_goal_diff = float(home_score - away_score)
        away_goal_diff = -home_goal_diff

        home_shots = value_or_zero(getattr(row, "HomeShots", 0.0))
        away_shots = value_or_zero(getattr(row, "AwayShots", 0.0))
        home_sot = value_or_zero(getattr(row, "HomeShotsOnGoal", 0.0))
        away_sot = value_or_zero(getattr(row, "AwayShotsOnGoal", 0.0))
        home_dangerous_attacks = value_or_zero(getattr(row, "HomeDangerousAttacks", 0.0))
        away_dangerous_attacks = value_or_zero(getattr(row, "AwayDangerousAttacks", 0.0))
        home_corner_kicks = value_or_zero(getattr(row, "HomeCornerKicks", 0.0))
        away_corner_kicks = value_or_zero(getattr(row, "AwayCornerKicks", 0.0))
        home_free_kicks = value_or_zero(getattr(row, "HomeFreeKicks", 0.0))
        away_free_kicks = value_or_zero(getattr(row, "AwayFreeKicks", 0.0))
        home_possession = value_or_zero(getattr(row, "HomePossession", 0.0))
        away_possession = value_or_zero(getattr(row, "AwayPossession", 0.0))
        home_tackles = value_or_zero(getattr(row, "HomeTackles", 0.0))
        away_tackles = value_or_zero(getattr(row, "AwayTackles", 0.0))
        home_successful_tackles = value_or_zero(getattr(row, "HomeSuccessfulTackles", 0.0))
        away_successful_tackles = value_or_zero(getattr(row, "AwaySuccessfulTackles", 0.0))
        home_interceptions = value_or_zero(getattr(row, "HomeInterceptions", 0.0))
        away_interceptions = value_or_zero(getattr(row, "AwayInterceptions", 0.0))
        home_aerials_won = value_or_zero(getattr(row, "HomeAerialsWon", 0.0))
        away_aerials_won = value_or_zero(getattr(row, "AwayAerialsWon", 0.0))
        home_dribbles = value_or_zero(getattr(row, "HomeDribbles", 0.0))
        away_dribbles = value_or_zero(getattr(row, "AwayDribbles", 0.0))

        for state, goals_for, goals_against, points, goal_diff in (
            (home_state, home_score, away_score, home_points, home_goal_diff),
            (away_state, away_score, home_score, away_points, away_goal_diff),
        ):
            state["matches"] = int(state["matches"]) + 1
            state["points"] = float(state["points"]) + points
            state["goals_for"] = float(state["goals_for"]) + goals_for
            state["goals_against"] = float(state["goals_against"]) + goals_against
            state["goal_diff"] = float(state["goal_diff"]) + goal_diff
            state["recent_points"].append(points)
            state["recent_goal_diff"].append(goal_diff)

        home_state["att_shots_for"] = float(home_state["att_shots_for"]) + home_shots
        away_state["att_shots_for"] = float(away_state["att_shots_for"]) + away_shots
        home_state["att_sot_for"] = float(home_state["att_sot_for"]) + home_sot
        away_state["att_sot_for"] = float(away_state["att_sot_for"]) + away_sot
        home_state["att_dangerous_attacks_for"] = float(home_state["att_dangerous_attacks_for"]) + home_dangerous_attacks
        away_state["att_dangerous_attacks_for"] = float(away_state["att_dangerous_attacks_for"]) + away_dangerous_attacks
        home_state["att_corner_kicks_for"] = float(home_state["att_corner_kicks_for"]) + home_corner_kicks
        away_state["att_corner_kicks_for"] = float(away_state["att_corner_kicks_for"]) + away_corner_kicks
        home_state["att_free_kicks_for"] = float(home_state["att_free_kicks_for"]) + home_free_kicks
        away_state["att_free_kicks_for"] = float(away_state["att_free_kicks_for"]) + away_free_kicks
        home_state["control_possession_for"] = float(home_state["control_possession_for"]) + home_possession
        away_state["control_possession_for"] = float(away_state["control_possession_for"]) + away_possession
        home_state["def_shots_against"] = float(home_state["def_shots_against"]) + away_shots
        away_state["def_shots_against"] = float(away_state["def_shots_against"]) + home_shots
        home_state["def_sot_against"] = float(home_state["def_sot_against"]) + away_sot
        away_state["def_sot_against"] = float(away_state["def_sot_against"]) + home_sot
        home_state["def_tackles_for"] = float(home_state["def_tackles_for"]) + home_tackles
        away_state["def_tackles_for"] = float(away_state["def_tackles_for"]) + away_tackles
        home_state["def_successful_tackles_for"] = float(home_state["def_successful_tackles_for"]) + home_successful_tackles
        away_state["def_successful_tackles_for"] = float(away_state["def_successful_tackles_for"]) + away_successful_tackles
        home_state["def_interceptions_for"] = float(home_state["def_interceptions_for"]) + home_interceptions
        away_state["def_interceptions_for"] = float(away_state["def_interceptions_for"]) + away_interceptions
        home_state["duels_aerials_won_for"] = float(home_state["duels_aerials_won_for"]) + home_aerials_won
        away_state["duels_aerials_won_for"] = float(away_state["duels_aerials_won_for"]) + away_aerials_won
        home_state["att_dribbles_for"] = float(home_state["att_dribbles_for"]) + home_dribbles
        away_state["att_dribbles_for"] = float(away_state["att_dribbles_for"]) + away_dribbles

        home_state["recent_att_sot_for"].append(home_sot)
        away_state["recent_att_sot_for"].append(away_sot)
        home_state["recent_att_corner_kicks_for"].append(home_corner_kicks)
        away_state["recent_att_corner_kicks_for"].append(away_corner_kicks)
        home_state["recent_att_free_kicks_for"].append(home_free_kicks)
        away_state["recent_att_free_kicks_for"].append(away_free_kicks)
        home_state["recent_def_sot_against"].append(away_sot)
        away_state["recent_def_sot_against"].append(home_sot)
        home_state["recent_possession_for"].append(home_possession)
        away_state["recent_possession_for"].append(away_possession)
        home_state["recent_def_tackles_for"].append(home_tackles)
        away_state["recent_def_tackles_for"].append(away_tackles)
        home_state["recent_def_successful_tackles_for"].append(home_successful_tackles)
        away_state["recent_def_successful_tackles_for"].append(away_successful_tackles)
        home_state["recent_def_interceptions_for"].append(home_interceptions)
        away_state["recent_def_interceptions_for"].append(away_interceptions)
        home_state["recent_duels_aerials_won_for"].append(home_aerials_won)
        away_state["recent_duels_aerials_won_for"].append(away_aerials_won)
        home_state["recent_att_dribbles_for"].append(home_dribbles)
        away_state["recent_att_dribbles_for"].append(away_dribbles)

        home_state["home_matches"] = int(home_state["home_matches"]) + 1
        home_state["home_points"] = float(home_state["home_points"]) + home_points
        away_state["away_matches"] = int(away_state["away_matches"]) + 1
        away_state["away_points"] = float(away_state["away_points"]) + away_points

        expected_home = expected_home_score(home_elo, away_elo)
        actual_home = 1.0 if home_score > away_score else 0.5 if home_score == away_score else 0.0
        elo_delta = ELO_K * (actual_home - expected_home)
        home_elo_state["elo"] = home_elo + elo_delta
        away_elo_state["elo"] = away_elo - elo_delta
        home_elo_state["last_match_date"] = match_date
        away_elo_state["last_match_date"] = match_date

    return pd.DataFrame(features)