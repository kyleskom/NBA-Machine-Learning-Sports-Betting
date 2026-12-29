"""Prepare live matchups, then build the numerical rows in the same order."""

from datetime import timedelta

import pandas as pd

from src.Predict.results import Matchup
from src.Utils.Dictionaries import canonical_team, team_index_current, team_positions
from src.Utils.features import REST, TEAM


def get_matchups(games, odds, prompt):
    accepted = []
    for home, away in games:
        if home not in team_index_current or away not in team_index_current:
            continue
        if odds is None:
            line = prompt(f"{home} vs {away}: ")
            hp = prompt(f"{home} odds: ")
            ap = prompt(f"{away} odds: ")
        else:
            prices = odds.get(f"{home}:{away}", {})
            line = prices.get("under_over_odds")
            hp = prices.get(home, {}).get("money_line_odds")
            ap = prices.get(away, {}).get("money_line_odds")
        accepted.append(Matchup.from_prices(home, away, line, hp, ap))
    return accepted


def scheduled_games(schedule, day):
    """Fallback for manual entry when the scoreboard is unavailable."""
    dates = pd.to_datetime(schedule["Date"], utc=True).dt.tz_convert("America/New_York")
    pairs = schedule.loc[dates.dt.date == day, ["Home Team", "Away Team"]]
    return pairs.values.tolist()


def live_rest(schedule, today):
    """Live convention: elapsed whole days plus one. Unseen teams default to seven."""
    past = schedule.loc[schedule["Date"] <= today]
    last_played = {}
    for column in ("Home Team", "Away Team"):
        for name, last in past.groupby(column)["Date"].max().items():
            team = canonical_team(name)
            last_played[team] = max(last, last_played.get(team, last))
    return {team: (today + timedelta(days=1) - last).days for team, last in last_played.items()}


def prepare_inputs(games, stats, schedule, today):
    """An unavailable team drops its whole matchup, including its prices."""
    if stats.empty or not games:
        return [], pd.DataFrame()
    positions = team_positions(stats["TEAM_NAME"])
    values = stats.drop(columns=["TEAM_ID", "TEAM_NAME", "index", "Date"], errors="ignore")
    # Providers sometimes include extra fields or reorder them between seasons.
    if set(TEAM).issubset(values):
        values = values[TEAM]
    rest = live_rest(schedule, today)
    accepted, rows = [], []
    for game in games:
        home, away = canonical_team(game.home), canonical_team(game.away)
        if home not in positions or away not in positions:
            continue
        home_stats = values.iloc[positions[home]]
        away_stats = values.iloc[positions[away]].add_suffix(".1")
        row = pd.concat([home_stats, away_stats])
        row[REST[0]], row[REST[1]] = rest.get(home, 7), rest.get(away, 7)
        rows.append(row)
        accepted.append(game)
    return accepted, pd.DataFrame(rows, dtype=float).reset_index(drop=True)
